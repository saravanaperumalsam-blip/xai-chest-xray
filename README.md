# Explainable AI for Multi-Disease Chest X-ray Analysis

A working prototype of the system from the paper *"Explainable AI for Multi-Disease Medical Imaging Using CNNs and Explainability Techniques"*.

You upload a chest X-ray. The system:
- predicts 14 thoracic findings at once (multi-label ChestX-ray14 classes)
- explains each top finding with **Grad-CAM**, **Integrated Gradients** and **LIME**
- produces a **PDF report**
- stores the study and **clinician feedback** in a database for the next training round

> Research prototype. Not a medical device and not for clinical diagnosis.

![Sample output: original X-ray, Grad-CAM, Integrated Gradients, LIME](docs/demo.png)
*Sample output on a chest X-ray (left to right): original, Grad-CAM, Integrated Gradients, LIME.*

**Tech stack:** Python · PyTorch · torchvision · torchxrayvision · Captum · LIME · OpenCV · Streamlit · FastAPI · SQLite · ReportLab

## Quick start

```bat
git clone https://github.com/saravanaperumalsam-blip/xai-chest-xray.git
cd xai-chest-xray
setup.bat      :: one time: venv, PyTorch (CUDA), libraries, pretrained model
run_app.bat    :: opens http://localhost:8501
```

## How it works

```
Upload (Streamlit UI / FastAPI) -> preprocess (crop, denoise, 224x224)
  -> multi-label CNN (DenseNet-121 / ResNet-50 / ensemble) -> 14 probabilities
  -> Grad-CAM + Integrated Gradients + LIME for the top findings
  -> PDF report -> SQLite (studies, predictions, feedback)
```

| Paper component | Where it is |
|---|---|
| Web upload interface | `app.py` (Streamlit) |
| Backend / integration API | `api.py` (FastAPI, docs at `/docs`) |
| Preprocessing (resize, normalise, denoise) | `xai/core.py` → `preprocess` |
| DenseNet-121, ResNet-50, ensemble | `xai/core.py`, `train.py` |
| Weighted loss, flip + intensity augmentation | `train.py` |
| Grad-CAM, Integrated Gradients, LIME | `xai/core.py` |
| PDF report | `xai/report.py` |
| Secure storage, audit trail, feedback | `xai/db.py` (SQLite in `storage/`) |
| Experiment tracking | `results/*_training_log.csv`, `*_test_metrics.csv` |
| AUC, precision, recall, F1 | `train.py` (test set, thresholds chosen on validation) |

## Detailed setup (Windows; everything stays inside the project folder)

1. Install **Python 3.12** from python.org. Tick *Add to PATH*. Optional: set the install folder to `D:\Python312`.
2. Update your **NVIDIA driver** (GeForce Experience or nvidia.com) so PyTorch can use the RTX 2050.
3. Double-click **`setup.bat`**. It runs once and downloads about 3 GB, all into this folder: the virtual environment, PyTorch with CUDA and the pretrained model. It finishes with a test prediction.
4. Double-click **`run_app.bat`**. Your browser opens at http://localhost:8501.
   - Optional: **`run_api.bat`** opens the REST API at http://localhost:8000/docs.

To try it, use `samples\sample_xray.jpg`.

## Training your own models (paper results)

The app starts with a DenseNet-121 that was already trained on ChestX-ray14 (from torchxrayvision), so it works immediately. To report **your own** numbers, train your own models.

**Recommended: Kaggle (free 16 GB GPU, dataset already hosted there)**
1. Import `train_kaggle.ipynb` at kaggle.com and add the dataset *NIH Chest X-rays*.
2. Turn on the GPU and Internet, then *Save & Run All*. This takes about 2–3 hours for both models.
3. Download `densenet121_best.pt`, `resnet50_best.pt` and `results.zip`.
4. Put the `.pt` files in `models\`. The app then lists each model plus **"Ensemble of your models"**.

**On this laptop (RTX 2050, 4 GB)**
1. Put the dataset in `data\nih\`. You need about 45 GB, plus about 5 GB for the resize cache.
2. Run `train_local.bat`, or `train_local.bat resnet50` for ResNet-50. By default it trains on a 20,000-image subset for 4 epochs, which takes a few hours.
3. If you stop it, run it again: it resumes where it stopped.

Results are written to `results\`:
- per-finding AUC, precision, recall and F1 (`*_test_metrics.csv`)
- the overall summary (`*_test_summary.json`)
- the training log for each epoch

## Resource settings (`env.bat`)

| Setting | Default | Effect |
|---|---|---|
| `CPU_THREADS` | 4 | Uses 4 of 12 CPU threads, so the PC stays usable |
| `LIME_SAMPLES` | 300 | Lower is faster; higher gives a smoother LIME map |
| `USE_GPU` | 1 | Set to 0 to force CPU |
| `DENOISE` | 1 | Light non-local-means denoising before prediction |

Only one model is kept in memory at a time. Everything (pip cache, PyTorch cache, temp files, uploads, reports, database) is stored in subfolders of this project.

## Folder layout

```
app.py, api.py            web app and REST API
train.py                  training + evaluation
train_kaggle.ipynb        same training on Kaggle's free GPU
xai/                      core (models, XAI), report, database, pipeline
models/                   your trained checkpoints (*.pt)
weights/                  downloaded pretrained weights
storage/                  uploads, PDF reports, xai.db
results/                  metrics and training logs
samples/                  test X-ray
```

## References

- Grad-CAM: Selvaraju et al., ICCV 2017
- Integrated Gradients: Sundararajan et al., ICML 2017
- LIME: Ribeiro et al., KDD 2016
- CheXNet: Rajpurkar et al., 2017
- ChestX-ray14: Wang et al., CVPR 2017
- Pretrained model: torchxrayvision, Cohen et al., MIDL 2022
- Sample image `samples/sample_xray.jpg`: from the torchxrayvision test set (Apache-2.0)
