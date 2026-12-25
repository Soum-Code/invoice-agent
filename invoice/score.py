"""Compare readings with hand-made labels, invoice by invoice.

Usage: python -m invoice.score data/labels/labels.json data/readings/NAME.json [dev|test]
"""
import json
import sys
from functools import cache
from math import comb
from pathlib import Path

from .checks import all_pass, run_checks
from .fields import CRITICAL, FIELDS, UNREADABLE, normalise_all

# The suppliers looked at while building (prompts, checks, image size); all others are the test set. And the shop that got the
# real invoices. Not in git: a GSTIN contains its owner's tax number.
SPLIT = Path(__file__).resolve().parents[1] / "data/labels/split.json"


@cache
def private(key):
    if not SPLIT.exists():
        sys.exit(f"{SPLIT} is missing. It is kept out of git, because it holds real GSTINs. Without it, score all invoices: leave out dev or test.")
    return json.loads(SPLIT.read_text(encoding="utf-8"))[key]


def right(field, truth, guess):
    """An unreadable value is only right if the reader also gave no answer: a guess would be unproven."""
    return guess in (None, UNREADABLE) if truth == UNREADABLE else truth == guess


def upper_limit(errors, n, confidence=0.90):
    """Highest true error rate still consistent with this result (one-sided Clopper-Pearson)."""
    if n == 0 or errors >= n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        p = (low + high) / 2
        chance = sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(errors + 1))
        low, high = (p, high) if chance > 1 - confidence else (low, p)
    return high


def score(labels, readings):
    """labels and readings: {invoice id: {field: value}}. An invoice with no reading counts as all wrong."""
    per_field = dict.fromkeys(FIELDS, 0)
    whole, wrong, passed, slipped = 0, [], 0, []
    for key, truth in labels.items():
        truth = normalise_all(truth)
        guess = normalise_all(readings[key]) if key in readings else None
        bad = [f for f in FIELDS if guess is None or not right(f, truth[f], guess[f])]
        for f in FIELDS:
            per_field[f] += f not in bad
        mistake = any(f in CRITICAL for f in bad)
        if guess and all_pass(run_checks(guess)):
            passed += 1
            if mistake:
                slipped.append(key)
        if mistake:
            wrong.append((key, [(f, truth[f], guess and guess[f]) for f in bad]))
        else:
            whole += 1
    return {"n": len(labels), "whole": whole, "per_field": per_field, "wrong": wrong, "passed": passed, "slipped": slipped}


def in_split(fields, split):
    return split is None or (fields["supplier_gstin"] in private("building_suppliers")) == (split == "dev")


def main(label_file, reading_file, split=None):
    with open(label_file, encoding="utf-8") as f:
        store = json.load(f)
    with open(reading_file, encoding="utf-8") as f:
        readings = {k: v["fields"] for k, v in json.load(f).items()}
    invoices = {k: v for k, v in store["invoices"].items() if v["type"] == "tax invoice" and in_split(v["fields"], split)}
    if not invoices:
        sys.exit("No labelled tax invoices yet.")
    if any(v["by"] == "claude" for v in invoices.values()):
        print("NOTE: Claude made these labels, not a person. Say so whenever you report this result.\n")
    r = score({k: v["fields"] for k, v in invoices.items()}, readings)
    n = r["n"]
    print(f"All critical fields right: {r['whole']}/{n} ({r['whole'] / n:.0%})")
    for f in FIELDS:
        print(f"  {f:16} {r['per_field'][f]:3}/{n}")
    e, p = len(r["slipped"]), r["passed"]
    print(f"\nIf 'all checks pass' approved invoices: {p}/{n} approved, {e} of them wrong "
          f"(true error rate could be up to {upper_limit(e, p):.0%}, 90% confidence) {r['slipped'] or ''}")
    for key, bad in r["wrong"]:
        print(f"\n{key}")
        for f, truth, guess in bad:
            print(f"  {f}: should be {truth!r}, read {guess!r}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
