"""SQLite storage: each analysed study, its predictions, and clinician feedback."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    patient_ref TEXT,
    image_path TEXT NOT NULL,
    model TEXT NOT NULL,
    predictions TEXT NOT NULL,
    report_path TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    study_id INTEGER NOT NULL REFERENCES studies(id),
    created_at TEXT NOT NULL,
    label TEXT NOT NULL,
    verdict TEXT NOT NULL,      -- correct | incorrect | unsure
    comment TEXT
);
"""


@contextmanager
def conn():
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        c.executescript(SCHEMA)
        yield c
        c.commit()
    finally:
        c.close()


def now():
    return datetime.now().isoformat(timespec="seconds")


def add_study(patient_ref, image_path, model, predictions) -> int:
    with conn() as c:
        cur = c.execute(
            "INSERT INTO studies(created_at, patient_ref, image_path, model, predictions) VALUES (?,?,?,?,?)",
            (now(), patient_ref, str(image_path), model, json.dumps(predictions)),
        )
        return cur.lastrowid


def set_report(study_id, path):
    with conn() as c:
        c.execute("UPDATE studies SET report_path=? WHERE id=?", (str(path), study_id))


def add_feedback(study_id, label, verdict, comment=""):
    with conn() as c:
        c.execute(
            "INSERT INTO feedback(study_id, created_at, label, verdict, comment) VALUES (?,?,?,?,?)",
            (study_id, now(), label, verdict, comment),
        )


def recent_studies(limit=20):
    with conn() as c:
        rows = c.execute("SELECT * FROM studies ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


def feedback_rows():
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT f.*, s.image_path FROM feedback f JOIN studies s ON s.id=f.study_id ORDER BY f.id DESC")]
