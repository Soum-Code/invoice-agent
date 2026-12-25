"""Compare two readings of the same labelled invoices, invoice by invoice.

Usage: python -m scripts.compare LABELS.json OLD.json NEW.json [dev|test]
"""
import json
import sys
from math import comb

from invoice.score import in_split, score


def paired_p(a, b):
    """Two-sided exact test: how likely a split at least this uneven is if both were equally good."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2**n)


def main(label_file, old_file, new_file, split=None):
    with open(label_file, encoding="utf-8") as f:
        invoices = json.load(f)["invoices"]
    labels = {k: v["fields"] for k, v in invoices.items() if v["type"] == "tax invoice" and in_split(v["fields"], split)}
    good = []
    for name in (old_file, new_file):
        with open(name, encoding="utf-8") as f:
            readings = {k: v["fields"] for k, v in json.load(f).items()}
        missing = labels.keys() - readings.keys()
        if missing:
            sys.exit(f"{name}: {len(missing)} of {len(labels)} invoices are not read yet, so the comparison would be unfair.")
        r = score(labels, readings)
        good.append(labels.keys() - {k for k, _ in r["wrong"]})
        print(f"{name}: {r['whole']}/{r['n']} fully right ({r['whole'] / r['n']:.0%}), "
              f"checks pass {r['passed']}, {len(r['slipped'])} of them wrong\n  {r['per_field']}")
    old, new = good
    print(f"Change: {100 * (len(new) - len(old)) / len(labels):+.0f} points, p = {paired_p(len(old - new), len(new - old)):.3f}")
    print("Right only in new:", sorted(new - old), "\nRight only in old:", sorted(old - new))


if __name__ == "__main__":
    main(*sys.argv[1:5])
