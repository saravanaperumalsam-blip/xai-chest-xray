"""PDF diagnostic report: predictions, confidence bars and explanation heatmaps."""
import io
from datetime import datetime

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config


def _img(arr, width_mm):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=width_mm * mm, height=width_mm * mm)


def build_report(path, study_id, patient_ref, model_name, preds, original, explanations):
    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="Chest X-ray XAI report")
    el = [
        Paragraph("Explainable AI Chest X-ray Report", ss["Title"]),
        Paragraph(f"Study #{study_id} &nbsp;|&nbsp; Patient ref: {patient_ref or '-'} &nbsp;|&nbsp; "
                  f"{datetime.now():%d %b %Y %H:%M}", ss["Normal"]),
        Paragraph(f"Model: {model_name}", ss["Normal"]),
        Spacer(1, 6 * mm),
    ]

    rows = [["Finding", "Score", "Result"]]
    for lab, p in preds.items():
        rows.append([lab.replace("_", " "), f"{p:.2f}",
                     "Likely present" if p >= config.POSITIVE_THRESHOLD else "Not detected"])
    t = Table(rows, colWidths=[70 * mm, 30 * mm, 50 * mm])
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b57")),
             ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
             ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
             ("FONTSIZE", (0, 0), (-1, -1), 9)]
    for i, (_, p) in enumerate(preds.items(), start=1):
        if p >= config.POSITIVE_THRESHOLD:
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fde2e2")))
    t.setStyle(TableStyle(style))
    el += [_img(original, 70), Spacer(1, 4 * mm), t, Spacer(1, 6 * mm)]

    for ex in explanations:
        el.append(Paragraph(f"Explanations for {ex.label.replace('_', ' ')} (score {ex.prob:.2f})", ss["Heading3"]))
        names = list(ex.maps)
        el.append(Table([[ _img(ex.maps[n], 52) for n in names], names],
                        colWidths=[58 * mm] * len(names)))
        el.append(Spacer(1, 4 * mm))

    el.append(Paragraph(
        "<i>Research prototype. Scores of 0.5 or more mean the finding is likely present at the model's "
        "operating threshold. Not a medical device and not for clinical diagnosis.</i>", ss["Normal"]))
    doc.build(el)
    return path
