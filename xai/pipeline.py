"""End-to-end workflow from the paper: upload -> preprocess -> predict -> explain -> report -> store."""
import time
import uuid

import cv2

from . import config, core, db, report

_models = {}


def get_model(key="pretrained"):
    if key not in _models:
        _models.clear()  # keep only one model in memory
        _models[key] = core.load_model(key)
    return _models[key]


def analyse(data: bytes, patient_ref="", model_key="pretrained", methods=("Grad-CAM", "Integrated Gradients", "LIME"),
            top_k=2, make_pdf=True):
    t0 = time.time()
    model = get_model(model_key)
    gray = core.load_image(data)
    small, x = core.preprocess(gray)

    name = f"{uuid.uuid4().hex[:12]}.png"
    img_path = config.UPLOADS_DIR / name
    cv2.imwrite(str(img_path), gray)

    preds = core.predict(model, x)
    t_pred = time.time() - t0

    # explain the top-k findings (positives first, always at least the top one)
    labels = list(preds)[:max(1, top_k)]
    explanations, timings = [], {}
    for lab in labels:
        ex = core.explain(model, small, x, lab, methods)
        explanations.append(ex)

    study_id = db.add_study(patient_ref, img_path, model.name, preds)
    pdf_path = None
    if make_pdf:
        pdf_path = config.REPORTS_DIR / f"report_{study_id}.pdf"
        report.build_report(pdf_path, study_id, patient_ref, model.name, preds, small, explanations)
        db.set_report(study_id, pdf_path)

    return {
        "study_id": study_id,
        "model": model.name,
        "device": str(core.device()),
        "predictions": preds,
        "image": small,
        "explanations": explanations,
        "report_path": pdf_path,
        "seconds": {"prediction": round(t_pred, 2), "total": round(time.time() - t0, 2)},
    }
