"""Train DenseNet-121 or ResNet-50 on NIH ChestX-ray14 (multi-label, 14 findings).

Matches the paper: ImageNet-pretrained CNN, weighted BCE loss for class imbalance,
horizontal flip + intensity augmentation, AUC / precision / recall / F1 evaluation.

Tuned for a 4 GB GPU (RTX 2050): mixed precision, batch 16 with gradient accumulation,
2 loader workers, and an optional one-time resize cache (45 GB of PNGs -> ~5 GB).

Examples (Windows, inside the project folder, venv active):
  python train.py --data D:\\XAI-ChestXray\\data\\nih --arch densenet121 --max-images 20000 --epochs 3   (quick run)
  python train.py --data D:\\XAI-ChestXray\\data\\nih --arch densenet121 --epochs 8                      (full run)
  python train.py --data /kaggle/input/data --arch resnet50 --batch 64 --accum 1 --workers 4             (Kaggle)
Add --resume to continue after stopping (Ctrl+C is safe; progress is saved each epoch).
"""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
          "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="folder with Data_Entry_2017.csv and the images_* folders")
    p.add_argument("--arch", default="densenet121", choices=["densenet121", "resnet50"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16, help="16 fits in 4 GB with mixed precision")
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation; effective batch = batch*accum")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--max-images", type=int, default=0, help="use a random subset (0 = all 112k)")
    p.add_argument("--cache", default=str(ROOT / "data" / "cache256"),
                   help="resize every image once to 256px here (fast loading); '' to disable")
    p.add_argument("--out", default=str(ROOT / "models"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights (not recommended)")
    return p.parse_args()


# ------------------------------------------------------------------------- data
def find_images(root: Path) -> dict:
    return {p.name: p for p in root.rglob("*.png")}


def build_tables(args):
    root = Path(args.data)
    df = pd.read_csv(root / "Data_Entry_2017.csv")
    paths = find_images(root)
    df = df[df["Image Index"].isin(paths)].copy()
    df["path"] = df["Image Index"].map(lambda n: str(paths[n]))
    for lab in LABELS:
        df[lab] = df["Finding Labels"].str.contains(lab, regex=False).astype(np.float32)

    # official patient-wise split if the list files are present
    tv_file, te_file = root / "train_val_list.txt", root / "test_list.txt"
    if tv_file.exists() and te_file.exists():
        test_names = set(te_file.read_text().split())
        test = df[df["Image Index"].isin(test_names)]
        trval = df[~df["Image Index"].isin(test_names)]
    else:
        pats = df["Patient ID"].unique()
        rng = np.random.default_rng(args.seed)
        te = set(rng.choice(pats, int(0.2 * len(pats)), replace=False))
        test, trval = df[df["Patient ID"].isin(te)], df[~df["Patient ID"].isin(te)]

    pats = trval["Patient ID"].unique()
    rng = np.random.default_rng(args.seed)
    va = set(rng.choice(pats, int(0.1 * len(pats)), replace=False))
    val, train = trval[trval["Patient ID"].isin(va)], trval[~trval["Patient ID"].isin(va)]

    if args.max_images:
        n = args.max_images
        train = train.sample(min(len(train), int(n * 0.7)), random_state=args.seed)
        val = val.sample(min(len(val), int(n * 0.1)), random_state=args.seed)
        test = test.sample(min(len(test), int(n * 0.2)), random_state=args.seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_cache(frames, cache_dir: Path):
    """Resize each needed image to 256px once (PNG ~45 KB instead of ~400 KB)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for f in frames for p in f["path"] if not (cache_dir / Path(p).name).exists()]
    if not todo:
        return
    print(f"Building resize cache for {len(todo)} images in {cache_dir} (one time only)...")
    t = time.time()
    for i, p in enumerate(todo, 1):
        Image.open(p).convert("L").resize((256, 256), Image.BILINEAR).save(cache_dir / Path(p).name)
        if i % 2000 == 0:
            print(f"  {i}/{len(todo)}  ({(time.time() - t) / i * (len(todo) - i) / 60:.0f} min left)")


class CXR(Dataset):
    def __init__(self, df, size, train, cache_dir=None):
        import torchvision.transforms as T

        self.paths = [str(cache_dir / Path(p).name) if cache_dir else p for p in df["path"]]
        self.y = torch.tensor(df[LABELS].values, dtype=torch.float32)
        norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train:
            self.tf = T.Compose([
                T.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.15, contrast=0.15),  # intensity variation
                T.Grayscale(3), T.ToTensor(), norm])
        else:
            self.tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.Grayscale(3), T.ToTensor(), norm])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("L")), self.y[i]


# ------------------------------------------------------------------------- model
def build_model(arch, pretrained=True):
    import torchvision

    if arch == "densenet121":
        m = torchvision.models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, len(LABELS))
    else:
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, len(LABELS))
    return m


@torch.no_grad()
def predict(model, loader, dev, amp):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast(dev.type, enabled=amp):
            ps.append(torch.sigmoid(model(x.to(dev, non_blocking=True)).float()).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def per_class_auc(y, p):
    out = {}
    for i, lab in enumerate(LABELS):
        out[lab] = roc_auc_score(y[:, i], p[:, i]) if 0 < y[:, i].sum() < len(y) else float("nan")
    return out


def best_thresholds(y, p):
    """Per-class threshold that maximises F1 on the validation set."""
    th = []
    for i in range(len(LABELS)):
        cands = np.linspace(0.05, 0.95, 19)
        f1s = [f1_score(y[:, i], p[:, i] >= t, zero_division=0) for t in cands]
        th.append(float(cands[int(np.argmax(f1s))]))
    return np.array(th)


def main():
    args = parse()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    print(f"Device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if amp else " - training on CPU will be very slow"))

    train, val, test = build_tables(args)
    print(f"Images  train {len(train)}  val {len(val)}  test {len(test)}")
    cache = Path(args.cache) if args.cache else None
    if cache:
        build_cache([train, val, test], cache)

    kw = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=amp,
              persistent_workers=args.workers > 0)
    tr_dl = DataLoader(CXR(train, args.size, True, cache), shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(CXR(val, args.size, False, cache), **kw)
    te_dl = DataLoader(CXR(test, args.size, False, cache), **kw)

    # weighted loss for class imbalance: pos_weight = negatives / positives
    pos = torch.tensor(train[LABELS].values.sum(0))
    pos_weight = ((len(train) - pos) / pos.clamp(min=1)).clamp(max=50).float()
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev))

    model = build_model(args.arch, not args.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    steps = args.epochs * (len(tr_dl) // args.accum)
    warm = max(1, int(0.05 * steps))

    def lr_at(step):  # linear warm-up then cosine decay; recomputed from args, so --epochs can change on resume
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + np.cos(np.pi * min(1.0, (step - warm) / max(1, steps - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler(enabled=amp)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results"; res_dir.mkdir(exist_ok=True)
    best_path, last_path = out / f"{args.arch}_best.pt", out.parent / "checkpoints" / f"{args.arch}_last.pth"
    last_path.parent.mkdir(exist_ok=True)
    log_path = res_dir / f"{args.arch}_training_log.csv"

    start, best_auc = 0, 0.0
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best_auc = ck["epoch"] + 1, ck["best_auc"]
        print(f"Resumed at epoch {start + 1}, best val AUC so far {best_auc:.4f}")

    for ep in range(start, args.epochs):
        model.train()
        t0, run = time.time(), 0.0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(tr_dl, 1):
            with torch.autocast(dev.type, enabled=amp):
                loss = crit(model(x.to(dev, non_blocking=True)), y.to(dev, non_blocking=True)) / args.accum
            scaler.scale(loss).backward()
            if i % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            run += loss.item() * args.accum
            if i % 200 == 0:
                eta = (time.time() - t0) / i * (len(tr_dl) - i) / 60
                print(f"  epoch {ep + 1} step {i}/{len(tr_dl)} loss {run / i:.4f}  ~{eta:.0f} min left in epoch")

        p, y = predict(model, va_dl, dev, amp)
        aucs = per_class_auc(y, p)
        mean_auc = float(np.nanmean(list(aucs.values())))
        mins = (time.time() - t0) / 60
        print(f"Epoch {ep + 1}/{args.epochs}  train loss {run / len(tr_dl):.4f}  val mean AUC {mean_auc:.4f}  ({mins:.1f} min)")
        new = not log_path.exists() or (ep == 0 and not args.resume)
        with open(log_path, "w" if new else "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["epoch", "train_loss", "val_mean_auc", "minutes"])
            w.writerow([ep + 1, round(run / len(tr_dl), 5), round(mean_auc, 5), round(mins, 1)])

        if mean_auc > best_auc:
            best_auc = mean_auc
            torch.save({"arch": args.arch, "labels": LABELS, "state_dict": model.state_dict(),
                        "val_mean_auc": mean_auc, "img_size": args.size}, best_path)
            print(f"  saved best model -> {best_path}")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best_auc": best_auc}, last_path)

    # ---------------- final evaluation on the held-out test set with the best model
    ck = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    pv, yv = predict(model, va_dl, dev, amp)
    th = best_thresholds(yv, pv)
    pt, yt = predict(model, te_dl, dev, amp)
    aucs = per_class_auc(yt, pt)
    pred = pt >= th
    rows = []
    for i, lab in enumerate(LABELS):
        rows.append({"finding": lab, "auc": round(aucs[lab], 4), "threshold": round(th[i], 2),
                     "precision": round(precision_score(yt[:, i], pred[:, i], zero_division=0), 4),
                     "recall": round(recall_score(yt[:, i], pred[:, i], zero_division=0), 4),
                     "f1": round(f1_score(yt[:, i], pred[:, i], zero_division=0), 4),
                     "positives_in_test": int(yt[:, i].sum())})
    df = pd.DataFrame(rows)
    df.to_csv(res_dir / f"{args.arch}_test_metrics.csv", index=False)
    summary = {"arch": args.arch, "test_images": len(test), "mean_auc": round(float(df["auc"].mean()), 4),
               "macro_precision": round(float(df["precision"].mean()), 4),
               "macro_recall": round(float(df["recall"].mean()), 4), "macro_f1": round(float(df["f1"].mean()), 4)}
    (res_dir / f"{args.arch}_test_summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(res_dir / f"{args.arch}_test_preds.npz", p=pt, y=yt)
    print(df.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"Copy {best_path.name} into the models folder (already there if trained locally) and restart the app.")


if __name__ == "__main__":
    main()
