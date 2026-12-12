"""Checks the install: GPU visible to PyTorch, pretrained model downloads, one test prediction."""
import time

import torch

print(f"PyTorch {torch.__version__}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU OK: {p.name}, {p.total_memory / 1024**3:.1f} GB")
else:
    print("GPU NOT visible - the app will use the CPU (slower). Update the NVIDIA driver and run setup.bat again.")

from xai import config, pipeline  # noqa: E402

t = time.time()
r = pipeline.analyse((config.ROOT / "samples" / "sample_xray.jpg").read_bytes(), "SETUP-TEST",
                     methods=("Grad-CAM",), top_k=1, make_pdf=False)
top = list(r["predictions"].items())[:3]
print(f"Test prediction on {r['device']} in {time.time() - t:.1f} s. Top findings: "
      + ", ".join(f"{k} {v:.2f}" for k, v in top))
print("Everything works.")
