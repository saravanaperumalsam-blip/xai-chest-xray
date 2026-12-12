"""Settings. Everything is stored inside the project folder (D:\\XAI-ChestXray),
and defaults are tuned to stay light on a 6-core / 16 GB / RTX 2050 (4 GB) laptop.
Override any value with an environment variable of the same name."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "storage"          # uploads, database, reports
WEIGHTS_DIR = ROOT / "weights"       # downloaded pretrained weights
MODELS_DIR = ROOT / "models"         # your own trained checkpoints (*.pt)
UPLOADS_DIR = DATA_DIR / "uploads"
REPORTS_DIR = DATA_DIR / "reports"
DB_PATH = DATA_DIR / "xai.db"

for d in (DATA_DIR, WEIGHTS_DIR, MODELS_DIR, UPLOADS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _env(name, default, cast=int):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


USE_GPU = _env("USE_GPU", 1) == 1     # uses the RTX 2050 if PyTorch can see it
CPU_THREADS = _env("CPU_THREADS", 4)  # 4 of your 12 threads, leaves the PC responsive
DENOISE = _env("DENOISE", 1) == 1
IG_STEPS = _env("IG_STEPS", 32)
IG_BATCH = _env("IG_BATCH", 8)
LIME_SAMPLES = _env("LIME_SAMPLES", 300)
LIME_BATCH = _env("LIME_BATCH", 16)
LIME_TOP = _env("LIME_TOP", 6)          # regions shown in the LIME map
POSITIVE_THRESHOLD = _env("POSITIVE_THRESHOLD", 0.5, float)
