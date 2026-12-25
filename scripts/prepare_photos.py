"""Unpack the Kaggle photos, drop exact copies and write upright, smaller working copies.

Usage: python scripts/prepare_photos.py
"""
import csv
import hashlib
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/raw/grocery.zip"
OUT = ROOT / "data/work/images"
MAX_SIDE = 2000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen, rows = {}, []
    with zipfile.ZipFile(ZIP) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            name = Path(info.filename).name  # never use the path stored in the zip
            if info.is_dir() or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            data = z.read(info)
            digest = hashlib.sha256(data).hexdigest()
            rows.append({"file": name, "sha256": digest, "copy_of": seen.get(digest, "")})
            if digest in seen:
                continue
            seen[digest] = name
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
            img.thumbnail((MAX_SIDE, MAX_SIDE))
            img.save(OUT / (Path(name).stem + ".jpg"), quality=88)
    with open(ROOT / "data/work/photos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "sha256", "copy_of"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} photos in the zip, {len(seen)} different")


if __name__ == "__main__":
    main()
