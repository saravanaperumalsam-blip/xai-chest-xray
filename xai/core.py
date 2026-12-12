"""Core of the prototype: model loading, prediction and the three explanation methods.

Every model is wrapped so it takes the same input: a (N, 1, 224, 224) float tensor
holding a grayscale X-ray scaled to [0, 1]. The wrapper converts that to whatever
the underlying network expects, and splits the network into `features` (last conv
block, used by Grad-CAM) and `head` (pooling + classifier + sigmoid).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

IMG_SIZE = 224

# The 14 ChestX-ray14 findings, in the order used by the NIH dataset CSV.
NIH_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]

torch.set_num_threads(config.CPU_THREADS)


# --------------------------------------------------------------------------- models
class XrvDenseNet(nn.Module):
    """torchxrayvision DenseNet-121 trained on NIH ChestX-ray14 (pretrained baseline)."""

    name = "DenseNet-121 (pretrained on ChestX-ray14, torchxrayvision)"

    def __init__(self):
        super().__init__()
        import torchxrayvision as xrv

        m = xrv.models.DenseNet(weights="densenet121-res224-nih", cache_dir=str(config.WEIGHTS_DIR))
        self.net = m
        keep = [i for i, p in enumerate(m.pathologies) if p]
        self.keep = keep
        self.labels = [m.pathologies[i] for i in keep]

    def features(self, x):
        x = x * 2048.0 - 1024.0  # xrv expects pixels in [-1024, 1024]
        return self.net.features(x)

    def head(self, f):
        out = F.relu(f)  # not in-place, so Grad-CAM gradients stay valid
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        out = torch.sigmoid(self.net.classifier(out))
        # op_norm rescales so 0.5 is each finding's calibrated operating threshold
        import torchxrayvision as xrv
        out = xrv.models.op_norm(out, self.net.op_threshs)
        return out[:, self.keep]

    def forward(self, x):
        return self.head(self.features(x))


class TorchvisionModel(nn.Module):
    """DenseNet-121 or ResNet-50 trained by train.py (your own checkpoint)."""

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(self, ckpt_path: Path):
        super().__init__()
        import torchvision

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.arch = ck["arch"]
        self.labels = ck["labels"]
        n = len(self.labels)
        if self.arch == "densenet121":
            net = torchvision.models.densenet121(weights=None)
            net.classifier = nn.Linear(net.classifier.in_features, n)
        elif self.arch == "resnet50":
            net = torchvision.models.resnet50(weights=None)
            net.fc = nn.Linear(net.fc.in_features, n)
        else:
            raise ValueError(f"Unknown arch {self.arch}")
        net.load_state_dict(ck["state_dict"])
        self.net = net
        auc = ck.get("val_mean_auc")
        self.name = f"{self.arch} (your model: {ckpt_path.name}" + (f", val AUC {auc:.3f})" if auc else ")")

    def _prep(self, x):
        x = x.repeat(1, 3, 1, 1)
        return (x - self.MEAN.to(x.device)) / self.STD.to(x.device)

    def features(self, x):
        x = self._prep(x)
        n = self.net
        if self.arch == "densenet121":
            return n.features(x)
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x))))

    def head(self, f):
        if self.arch == "densenet121":
            f = F.relu(f)
            return torch.sigmoid(self.net.classifier(F.adaptive_avg_pool2d(f, 1).flatten(1)))
        return torch.sigmoid(self.net.fc(F.adaptive_avg_pool2d(f, 1).flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))


class Ensemble(nn.Module):
    """Averages the probabilities of several models that share the same labels."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.labels = models[0].labels
        self.name = "Ensemble: " + " + ".join(m.arch for m in models)

    def forward(self, x):
        return torch.stack([m(x) for m in self.models]).mean(0)


def available_models() -> dict[str, str]:
    """Display name -> key. Your own checkpoints in models/ appear automatically."""
    opts = {"DenseNet-121 pretrained (ChestX-ray14)": "pretrained"}
    ckpts = sorted(config.MODELS_DIR.glob("*.pt"))
    for p in ckpts:
        opts[f"Your model: {p.stem}"] = str(p)
    if len(ckpts) >= 2:
        opts["Ensemble of your models"] = "ensemble"
    return opts


def device() -> torch.device:
    if config.USE_GPU and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(key: str) -> nn.Module:
    if key == "pretrained":
        m = XrvDenseNet()
    elif key == "ensemble":
        m = Ensemble([TorchvisionModel(p) for p in sorted(config.MODELS_DIR.glob("*.pt"))])
    else:
        m = TorchvisionModel(Path(key))
    return m.eval().to(device())


# ----------------------------------------------------------------------- preprocessing
def load_image(data: bytes) -> np.ndarray:
    """Decode bytes (PNG/JPG) to a grayscale uint8 image. Handles 16-bit PNGs."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image. Please upload a PNG or JPG chest X-ray.")
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def preprocess(gray: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Center-crop to square, light denoise, resize to 224. Returns (display img, tensor)."""
    h, w = gray.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = gray[y0:y0 + s, x0:x0 + s]
    sq = cv2.fastNlMeansDenoising(sq, None, h=3) if config.DENOISE else sq
    small = cv2.resize(sq, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(small).float().div(255.0)[None, None]
    return small, t


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, x: torch.Tensor) -> dict[str, float]:
    p = model(x.to(device()))[0].cpu().numpy()
    return dict(sorted(zip(model.labels, p.tolist()), key=lambda kv: -kv[1]))


def _norm(m: np.ndarray) -> np.ndarray:
    m = m - m.min()
    return m / (m.max() + 1e-8)


def grad_cam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    """Grad-CAM (Selvaraju et al. 2017) on the last convolutional block."""
    members = model.models if isinstance(model, Ensemble) else [model]
    cams = []
    for m in members:
        xx = x.to(device())
        f = m.features(xx)
        f.retain_grad()
        out = m.head(f)[0, cls]
        m.zero_grad()
        out.backward()
        w = f.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * f).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cams.append(_norm(cam[0, 0].detach().cpu().numpy()))
    return _norm(np.mean(cams, 0))


def integrated_gradients(model, x: torch.Tensor, cls: int) -> np.ndarray:
    """Integrated Gradients (Sundararajan et al. 2017) from a black baseline."""
    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(lambda inp: model(inp))
    xx = x.to(device()).requires_grad_(True)
    attr = ig.attribute(xx, baselines=torch.zeros_like(xx), target=cls,
                        n_steps=config.IG_STEPS, internal_batch_size=config.IG_BATCH)
    a = attr[0, 0].detach().cpu().numpy()
    a = np.abs(a)
    a = cv2.GaussianBlur(a, (0, 0), 3)  # smooth pixel noise so regions are visible
    return _norm(a)


def lime_explain(model, small: np.ndarray, cls: int) -> np.ndarray:
    """LIME (Ribeiro et al. 2016) over superpixels; returns a weight map of the top regions."""
    from lime import lime_image
    from skimage.segmentation import slic

    def classify(batch_rgb):
        g = torch.from_numpy(batch_rgb[..., 0].astype(np.float32) / 255.0)[:, None]
        out = []
        with torch.no_grad():
            for i in range(0, len(g), config.LIME_BATCH):
                out.append(model(g[i:i + config.LIME_BATCH].to(device())).cpu().numpy())
        return np.concatenate(out)

    rgb = np.stack([small] * 3, -1)
    exp = lime_image.LimeImageExplainer(random_state=0).explain_instance(
        rgb, classify, labels=(cls,), top_labels=None, hide_color=0,
        num_samples=config.LIME_SAMPLES, batch_size=config.LIME_BATCH,
        segmentation_fn=lambda im: slic(im, n_segments=50, compactness=10, start_label=0),
    )
    seg = exp.segments
    top = [(sp, wt) for sp, wt in sorted(exp.local_exp[cls], key=lambda kv: -kv[1]) if wt > 0][:config.LIME_TOP]
    m = np.zeros(seg.shape, np.float32)
    for rank, (sp, _) in enumerate(top):
        m[seg == sp] = 1.0 - rank / (2 * max(1, len(top)))  # strongest region = 1.0
    return m


def overlay(small: np.ndarray, heat: np.ndarray, alpha: float = 0.45, regions_only=False) -> np.ndarray:
    """Blend a [0,1] heatmap onto the grayscale X-ray. Returns an RGB uint8 image.
    regions_only: colour only highlighted regions (used for LIME) and outline them."""
    base = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    hm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(base, 1 - alpha, hm, alpha, 0)
    if regions_only:
        mask = (heat > 0).astype(np.uint8)
        out = np.where(mask[..., None] == 1, out, base)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 255, 255), 1)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


@dataclass
class Explanation:
    label: str
    prob: float
    maps: dict[str, np.ndarray]  # method -> RGB overlay


def explain(model, small, x, label: str, methods=("Grad-CAM", "Integrated Gradients", "LIME")):
    cls = model.labels.index(label)
    fns = {
        "Grad-CAM": lambda: grad_cam(model, x, cls),
        "Integrated Gradients": lambda: integrated_gradients(model, x, cls),
        "LIME": lambda: lime_explain(model, small, cls),
    }
    maps = {m: overlay(small, fns[m](), regions_only=(m == "LIME")) for m in methods}
    with torch.no_grad():
        prob = float(model(x.to(device()))[0, cls])
    return Explanation(label, prob, maps)
