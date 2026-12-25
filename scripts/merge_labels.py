"""Merge the two independent Claude readings of the photos into data/labels/claude.json.

Usage: python scripts/merge_labels.py
First run: writes data/work/disagree.json, the photos where the readers differ. A third reader settles
them in data/work/pass/C.json (same format as the readers' files). Second run: writes the labels.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from invoice.checks import all_pass, run_checks  # noqa: E402
from invoice.fields import FIELDS  # noqa: E402
from invoice.reader import to_fields  # noqa: E402

PASS = ROOT / "data/work/pass"


def load(letter):
    rows = {}
    for f in sorted(PASS.glob(f"{letter}*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            rows[r["photo"]] = r
    return rows


def view(row):
    return {"type": row["type"], **(to_fields(row) if row["type"] == "tax invoice" else dict.fromkeys(FIELDS))}


def main():
    a, b, c = load("A"), load("B"), load("C")
    names = [p.name for p in sorted((ROOT / "data/work/images").glob("*.jpg"))]
    keys = [f"{i:03d}" for i in range(len(names))]
    missing = [k for k in keys if k not in a or k not in b]
    if missing:
        sys.exit(f"Not read by both: {missing}")
    differ = {}
    for k in keys:
        va, vb = view(a[k]), view(b[k])
        d = {f: [va[f], vb[f]] for f in va if va[f] != vb[f]}
        if d:
            differ[k] = d
    counts = {f: sum(f in d for d in differ.values()) for f in ("type", *FIELDS)}
    print(f"{len(keys) - len(differ)}/{len(keys)} photos read the same by both. Differences: {counts}")
    (ROOT / "data/work/disagree.json").write_text(json.dumps(differ, indent=1, ensure_ascii=False), encoding="utf-8")
    left = [k for k in differ if k not in c]
    if left:
        print(f"{len(left)} photos still need the third reader")
        return

    store, problems = {"photos": {}, "invoices": {}}, []
    first, looks = {}, set()
    for k in keys:
        row = c.get(k, a[k])
        v, name = view(row), names[int(k)]
        # Pages of one invoice carry the same number. Without a number, a photo stands alone. A reprint with
        # another total is another paper.
        home = name
        if v["type"] == "tax invoice" and v["invoice_number"] not in (None, "?"):
            home = first.setdefault(v["invoice_number"], name)
            total = store["invoices"].get(home, {"fields": {"total": None}})["fields"]["total"]
            if v["total"] and total and v["total"] != total:
                home = name
        # The same page photographed again adds nothing.
        look = (home, a[k]["page"], a[k]["continued"], v["total"])
        store["photos"][name] = {"invoice": home, "rotate": 0, "copy": look in looks}
        looks.add(look)
        fields = {f: v[f] for f in FIELDS}
        inv = store["invoices"].setdefault(home, {"type": v["type"], "fields": fields, "by": "claude", "settled": k in c})
        if home != name:
            for f in FIELDS:
                old = inv["fields"][f]
                partly_hidden = f == "supplier_name" and old and (fields[f] or "").endswith(old)
                if old in (None, "?") or partly_hidden:
                    inv["fields"][f] = fields[f] or old
                elif fields[f] not in (None, "?", old):
                    problems.append((home, name, f, old, fields[f]))
            inv["settled"] |= k in c
    (ROOT / "data/labels/claude.json").write_text(json.dumps(store, indent=1, ensure_ascii=False), encoding="utf-8")
    tax = [i for i in store["invoices"].values() if i["type"] == "tax invoice"]
    odd = [(k, [c[0] for c in run_checks(i["fields"]) if c[1] == "fail"]) for k, i in store["invoices"].items()
           if i["type"] == "tax invoice" and not all_pass(run_checks(i["fields"]))]
    print(f"{len(tax)} tax invoices, {len(store['invoices']) - len(tax)} other papers")
    print(f"{len(problems)} values differ between pages of one invoice:", *problems, sep="\n  ")
    print(f"{len(odd)} invoices do not pass the checks:", *odd, sep="\n  ")


if __name__ == "__main__":
    main()
