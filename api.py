"""REST API (FastAPI) for integrating with other systems. Run with run_api.bat,
then open http://localhost:8000/docs to try it."""
import base64
import io

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from xai import config, core, db, pipeline

app = FastAPI(title="XAI Chest X-ray API", version="1.0")


def _b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/health")
def health():
    return {"status": "ok", "device": str(core.device()), "models": list(core.available_models())}


@app.post("/predict")
async def predict(file: UploadFile = File(...), patient_ref: str = Form(""), top_k: int = Form(1),
                  methods: str = Form("Grad-CAM,Integrated Gradients,LIME"), model: str = Form("pretrained")):
    try:
        r = pipeline.analyse(await file.read(), patient_ref, model,
                             tuple(m.strip() for m in methods.split(",") if m.strip()), top_k)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {
        "study_id": r["study_id"], "model": r["model"], "device": r["device"], "seconds": r["seconds"],
        "predictions": r["predictions"],
        "positive": [k for k, v in r["predictions"].items() if v >= config.POSITIVE_THRESHOLD],
        "explanations": [{"label": e.label, "score": e.prob,
                          "maps_png_base64": {k: _b64(v) for k, v in e.maps.items()}} for e in r["explanations"]],
        "report_url": f"/report/{r['study_id']}",
    }


@app.get("/report/{study_id}")
def get_report(study_id: int):
    p = config.REPORTS_DIR / f"report_{study_id}.pdf"
    if not p.exists():
        raise HTTPException(404, "Report not found")
    return FileResponse(p, media_type="application/pdf", filename=p.name)


@app.post("/feedback")
def feedback(study_id: int = Form(...), label: str = Form(...), verdict: str = Form(...), comment: str = Form("")):
    if verdict not in ("correct", "incorrect", "unsure"):
        raise HTTPException(400, "verdict must be correct, incorrect or unsure")
    db.add_feedback(study_id, label, verdict, comment)
    return {"saved": True}
