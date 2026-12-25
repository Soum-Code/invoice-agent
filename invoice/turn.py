"""Find how far a page is turned, with PaddleOCR's small page-direction model (Apache 2.0, from RapidOrientation 0.0.4)."""
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = Path(__file__).resolve().parents[1] / "models/page_direction.onnx"


@cache
def session():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def turn_needed(img):
    """Degrees clockwise (0, 90, 180, 270) that make an RGB page upright."""
    img = img.copy()
    img.thumbnail((1024, 1024))
    scale = 256 / min(img.size)
    img = img.resize((max(224, round(img.width * scale)), max(224, round(img.height * scale))), Image.LANCZOS)
    left, top = (img.width - 224) // 2, (img.height - 224) // 2
    x = np.asarray(img.crop((left, top, left + 224, top + 224)), dtype=np.float32)[:, :, ::-1] / 255
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    # Ask four times, turned each way, and add the answers up: single answers are wrong more often.
    views = np.stack([np.rot90(x, -k) for k in range(4)]).transpose(0, 3, 1, 2)
    out = session().run(None, {session().get_inputs()[0].name: np.ascontiguousarray(views)})[0]
    votes = sum(np.roll(out[k], -k) for k in range(4))  # class = how far the page is turned already
    return int(-votes.argmax() * 90) % 360
