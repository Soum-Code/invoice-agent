"""How likely is it that every critical field was read correctly, and is that enough to approve?

The weights come from scripts/train_decision.py. This file only applies them, so the app needs no ML library.
"""
import json
import math
import os
from functools import cache
from pathlib import Path

from .checks import all_pass
from .fields import CRITICAL

MODEL = Path(__file__).resolve().parents[1] / "models/decision.json"


def features(sure, checks):
    """One row for the model: how unsure the reader was, and how the plain-code checks went."""
    doubt = [-math.log(max(sure.get(f, 0.0), 1e-6)) for f in CRITICAL]
    status = {name: result for name, result, _ in checks}
    return [
        sum(doubt),
        max(doubt),
        -math.log(max(sure.get("invoice_number", 0.0), 1e-6)),  # no check can catch a wrong number
        float(status.get("amounts add up") != "pass"),
        float(any(status.get(c) != "pass" for c in ("supplier_gstin", "buyer_gstin"))),
        float(status.get("nothing missing") != "pass"),
    ]


@cache
def model():
    return json.loads(MODEL.read_text(encoding="utf-8")) if MODEL.exists() else None


def score(sure, checks):
    """Estimated chance that all critical fields are right, or None if it cannot be estimated."""
    m = model()
    if not m or not sure:
        return None
    z = m["intercept"] + sum(w * (x - mu) / sd for w, x, mu, sd in zip(m["weights"], features(sure, checks), m["mean"], m["sd"]))
    return 1 / (1 + math.exp(min(-z, 700)))  # exp fails above 709


def may_approve(chance, checks):
    """Off unless AUTO_APPROVE=1 and OUR_GSTIN is set, as when the threshold was chosen. A failed or impossible check always sends the invoice to a person."""
    m = model()
    return (
        os.environ.get("AUTO_APPROVE") == "1"
        and m is not None
        and m["threshold"] is not None
        and chance is not None
        and chance >= m["threshold"]
        and all_pass(checks)
        and any(name == "addressed to us" for name, _, _ in checks)
    )
