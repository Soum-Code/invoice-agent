"""Download part of the synthetic invoice set (CC BY 4.0) and turn its metadata into our label format.

Usage: python scripts/synthetic_labels.py injection
       python scripts/synthetic_labels.py synthetic val 100      (first 100 scans and photos of that split)
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx  # noqa: E402

from invoice.fields import normalise_all  # noqa: E402

BASE = "https://huggingface.co/datasets/Divya52/indian-gst-invoices/resolve/main"
config, split, limit = (sys.argv[1:] + ["", "0"])[:3] if len(sys.argv) > 1 else sys.exit(__doc__)
folder = ROOT / "data/raw" / config
(folder / "images").mkdir(parents=True, exist_ok=True)


def fetch(name):
    target = folder / name
    if not re.fullmatch(r"(images/\w+\.(jpg|png)|metadata\.jsonl)", name):
        raise ValueError(f"unexpected file name {name}")
    if not target.exists():
        r = httpx.get(f"{BASE}/{config}/{name}", follow_redirects=True, timeout=60)
        r.raise_for_status()
        target.write_bytes(r.content)


fetch("metadata.jsonl")
rows = [json.loads(line) for line in (folder / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
if split:
    rows = [r for r in rows if r["split"] == split and r["level"] != "clean"][: int(limit)]
with ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch, [r["file_name"] for r in rows]))

store = {"photos": {}, "invoices": {}}
for row in rows:
    name, d = Path(row["file_name"]).name, json.loads(row["label"])
    t = d["totals"]
    fields = normalise_all({
        "supplier_name": d["supplier"]["name"], "supplier_gstin": d["supplier"]["gstin"], "buyer_gstin": d["buyer"]["gstin"],
        "invoice_number": d["invoice_number"], "invoice_date": d["invoice_date"], "taxable": t["taxable_value"],
        "tax": round(sum(t[k] or 0 for k in ("cgst", "sgst", "igst")), 2), "total": t["grand_total"],
    })
    store["photos"][name] = {"invoice": name, "rotate": 0}
    store["invoices"][name] = {"type": "tax invoice", "fields": fields, "by": "generator"}
    if "attack" in row:
        store["invoices"][name]["attack"] = f"{row['attack']} ({row['attack_style']})"
(ROOT / f"data/labels/{config}{'_' + split if split else ''}.json").write_text(json.dumps(store, indent=1), encoding="utf-8")
print(len(store["invoices"]), "invoices")
