"""Zip the code and labels the Kaggle notebook needs. The photos come from the public dataset. Usage: python scripts/pack_kaggle.py"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("invoice/*.py", "models/*", "scripts/*.py", "train/*", "data/labels/claude.json")
with zipfile.ZipFile(ROOT / "kaggle_upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for part in PARTS:
        for f in ROOT.glob(part):
            if f.is_file():
                z.write(f, f.relative_to(ROOT))
print((ROOT / "kaggle_upload.zip").stat().st_size // 10**6, "MB")
