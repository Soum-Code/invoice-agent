"""Labelling page for the invoice photos. Runs on this computer only.

Usage: python -m uvicorn invoice.label:app --port 8100
"""
import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel

from .checks import run_checks
from .fields import FIELDS, NAMES, UNREADABLE, normalise
from .turn import turn_needed

ROOT = Path(__file__).resolve().parents[1]
IMAGES = Path(os.environ.get("LABEL_IMAGES", ROOT / "data/work/images"))
LABELS = Path(os.environ.get("LABEL_FILE", ROOT / "data/labels/labels.json"))
TYPES = ("tax invoice", "other paper", "unusable photo")

app = FastAPI()


class Label(BaseModel):
    photo: str
    rotate: int
    invoice: str  # the first photo of this invoice
    type: str
    fields: dict[str, str]


def photos():
    return sorted(p.name for p in IMAGES.glob("*.jpg"))


def load():
    if LABELS.exists():
        return json.loads(LABELS.read_text(encoding="utf-8"))
    return {"photos": {}, "invoices": {}}


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("label.html"))


@app.get("/state")
def state():
    return {"photos": photos(), "store": load(), "fields": NAMES, "types": TYPES}


@app.get("/image/{name}")
def image(name: str, rotate: int = 0):
    if name not in photos() or rotate not in (0, 90, 180, 270):
        raise HTTPException(404)
    out = io.BytesIO()
    Image.open(IMAGES / name).rotate(-rotate, expand=True).save(out, "JPEG", quality=88)
    return Response(out.getvalue(), media_type="image/jpeg")


@app.get("/turn/{name}")
def turn(name: str):
    if name not in photos():
        raise HTTPException(404)
    return turn_needed(Image.open(IMAGES / name).convert("RGB"))


@app.post("/save")
def save(label: Label):
    names, store = photos(), load()
    if label.photo not in names or label.rotate not in (0, 90, 180, 270) or label.type not in TYPES:
        raise HTTPException(400, "Unknown photo, rotation or type.")
    if label.invoice != label.photo:
        if store["photos"].get(label.invoice, {}).get("invoice") != label.invoice:
            raise HTTPException(400, "Save the first page of that invoice first.")
        if any(p["invoice"] == label.photo for n, p in store["photos"].items() if n != label.photo):
            raise HTTPException(400, "Other pages belong to this photo. Move those pages first.")
        store["invoices"].pop(label.photo, None)

    fields, errors = {}, {}
    for f in FIELDS:
        try:
            fields[f] = normalise(f, label.fields.get(f)) if label.type == "tax invoice" else None
        except ValueError as e:
            errors[f] = str(e)
    if errors:
        raise HTTPException(422, errors)

    store["photos"][label.photo] = {"invoice": label.invoice, "rotate": label.rotate}
    store["invoices"][label.invoice] = {"type": label.type, "fields": fields, "by": "person"}
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    temp = LABELS.with_suffix(".tmp")
    temp.write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, LABELS)  # a crash while writing cannot damage the old file

    # Typing slips often break these. They are hints: the paper itself can be wrong.
    seen = {k: v for k, v in fields.items() if v != UNREADABLE}
    hints = [
        f"{name}: {why or 'does not match its check digit or rule'}"
        for name, result, why in run_checks(seen)
        if result == "fail" and name not in ("nothing missing", "date is sensible")
    ] if label.type == "tax invoice" else []
    return {"store": store, "hints": hints}
