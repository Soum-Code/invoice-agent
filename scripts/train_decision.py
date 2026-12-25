"""Train the model that decides whether an invoice can pass without a person, then test it once on unseen suppliers.

Usage: python scripts/train_decision.py

Rules fixed on 24 December 2026, before any test reading was looked at:
- Fit on the development suppliers and the synthetic invoices. Test on the suppliers never used for building.
- Every training invoice is scored by a model that has not seen its supplier.
- Threshold: chosen on the real development invoices only, because easy synthetic ones would hide the errors on
  real ones. It is the one that passes most while the upper limit of the error rate stays at or below TARGET.
  If none does, the threshold is null and nothing is approved automatically.
- Real invoices must be addressed to the shop they were sent to (OUR_GSTIN), as in the running app.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from invoice.checks import all_pass, run_checks  # noqa: E402
from invoice.decision import MODEL, features  # noqa: E402
from invoice.fields import CRITICAL, normalise_all  # noqa: E402
from invoice.score import in_split, private, right, upper_limit  # noqa: E402

TARGET, FOLDS = 0.05, 5


def load(label_file, reading_file, split=None):
    labels = json.loads((ROOT / "data/labels" / label_file).read_text(encoding="utf-8"))["invoices"]
    readings = json.loads((ROOT / "data/readings" / reading_file).read_text(encoding="utf-8"))
    os.environ["OUR_GSTIN"] = private("shop") if label_file == "claude.json" else ""  # the buyer on every real invoice
    x, y, passed, supplier = [], [], [], []
    for key, label in labels.items():
        if label["type"] != "tax invoice" or not in_split(label["fields"], split):
            continue
        if key not in readings:
            sys.exit(f"{key} has no reading. Finish the reading first.")
        truth, guess = normalise_all(label["fields"]), normalise_all(readings[key]["fields"])
        checks = run_checks(guess)
        x.append(features(readings[key]["sure"], checks))
        y.append(all(right(f, truth[f], guess[f]) for f in CRITICAL))
        passed.append(all_pass(checks))
        supplier.append(truth["supplier_gstin"] or key)
    return np.array(x), np.array(y, float), np.array(passed), np.array(supplier)


def fit(x, y):
    """Logistic regression with a small penalty on the weights, by Newton's method."""
    mean, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    a = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    w, penalty = np.zeros(a.shape[1]), np.diag([1e-6] + [1.0] * x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-a @ w))
        w -= np.linalg.solve(a.T @ (a * (p * (1 - p))[:, None]) + penalty, a.T @ (p - y) + penalty @ w)
    return {"intercept": w[0], "weights": w[1:].tolist(), "mean": mean.tolist(), "sd": sd.tolist()}


def predict(m, x):
    return 1 / (1 + np.exp(-(m["intercept"] + ((x - m["mean"]) / m["sd"]) @ m["weights"])))


def curve(chance, y, passed):
    """(threshold, approved, wrong) for every possible threshold, most careful first."""
    return [(float(t), int(k.sum()), int((1 - y[k]).sum()))
            for t in sorted(set(chance[passed]), reverse=True) for k in [passed & (chance >= t)]]


def show(name, y, k, supplier):
    n, approved, wrong = len(y), int(k.sum()), int((1 - y[k]).sum())
    shops, bad = len(set(supplier[k])), len(set(supplier[k & (y == 0)]))
    print(f"  {name:34} {approved:3}/{n} pass ({approved / n:4.0%}), {wrong} wrong, upper limit {upper_limit(wrong, approved):.0%}")
    print(f"  {'':34} suppliers with a wrong one: {bad} of {shops}, upper limit {upper_limit(bad, shops):.0%}")


def main():
    real, made = load("claude.json", "qwen3.5-4b.json", "dev"), load("synthetic_val.json", "qwen3.5-4b_synthetic.json")
    x, y, passed, supplier = (np.concatenate(p) for p in zip(real, made))
    fold = np.random.default_rng(0).permutation(len(set(supplier)))[np.unique(supplier, return_inverse=True)[1]] % FOLDS
    chance = np.zeros(len(y))
    for f in range(FOLDS):
        chance[fold == f] = predict(fit(x[fold != f], y[fold != f]), x[fold == f])
    is_real = np.arange(len(y)) < len(real[1])
    good = [(t, a, e) for t, a, e in curve(chance, y, passed & is_real) if upper_limit(e, a) <= TARGET]
    threshold = max(good, key=lambda g: g[1])[0] if good else None
    m = fit(x, y) | {"threshold": threshold}
    print(f"Training: {len(real[1])} development + {len(made[1])} synthetic invoices, {int(y.sum())} read fully right")
    print("  Used to choose the threshold, so these are not results:")
    for name, part in (("real", is_real), ("synthetic", ~is_real)):
        show(f"{name}: all checks pass", y[part], passed[part], supplier[part])
    if threshold is None:
        print(f"  No threshold keeps the upper limit at {TARGET:.0%} or below. Nothing will be approved automatically.")
    else:
        show(f"real: checks + chance >= {threshold:.3f}", y[is_real], (passed & (chance >= threshold))[is_real], supplier[is_real])
    MODEL.write_text(json.dumps(m, indent=1), encoding="utf-8")

    x, y, passed, supplier = load("claude.json", "qwen3.5-4b.json", "test")
    chance = predict(m, x)
    print(f"\nTest: {len(y)} invoices from {len(set(supplier))} unseen suppliers, {int(y.sum())} read fully right")
    show("all checks pass", y, passed, supplier)
    if threshold is not None:
        show(f"checks + chance >= {threshold:.3f}", y, passed & (chance >= threshold), supplier)
    pairs = [(a > b) + (a == b) / 2 for a in chance[y == 1] for b in chance[y == 0]]
    print(f"  Right invoices ranked above wrong ones: {np.mean(pairs) if pairs else float('nan'):.0%} (50% is guessing)")
    print("  The limit per invoice assumes that errors are independent. Invoices from one supplier share a layout, so also look")
    print(f"  at the limit per supplier. This test cannot show {TARGET:.0%}: that needs 45 approvals without an error, and only 36 of")
    print("  the 50 test invoices can pass every check even when they are read perfectly.")
    (ROOT / "data/readings/test_curve.json").write_text(json.dumps(curve(chance, y, passed)), encoding="utf-8")


if __name__ == "__main__":
    main()
