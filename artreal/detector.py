import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "artreal.onnx"
WHOLE_PATH = ROOT / "models" / "artreal-whole.onnx"
THRESHOLDS_PATH = ROOT / "config" / "thresholds.json"
RESIZE = 440
CROP = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRID = 3


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def resize_short(img, size):
    w, h = img.size
    if w <= h:
        return img.resize((size, int(size * h / w)), Image.BILINEAR)
    return img.resize((int(size * w / h), size), Image.BILINEAR)


def crop_at(img, fx, fy, size=CROP):
    w, h = img.size
    left = int(round((w - size) * fx))
    top = int(round((h - size) * fy))
    return img.crop((left, top, left + size, top + size))


def recompress(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def to_array(img):
    a = np.asarray(img, dtype=np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def whole_array(img):
    a = np.asarray(img.resize((CROP, CROP), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
    return a.transpose(2, 0, 1)


def load_network(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("ARTREAL_THREADS", "0"))
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def run(session, array):
    return session.run(None, {session.get_inputs()[0].name: array[None]})[0].item()


def make_views(img):
    base = resize_short(img, RESIZE)
    half = img.resize((max(1, img.width // 2), max(1, img.height // 2)), Image.BILINEAR)
    return [
        ("original", "Original", crop_at(base, 0.5, 0.5)),
        ("start", "Top or left side", crop_at(base, 0.0, 0.0)),
        ("end", "Bottom or right side", crop_at(base, 1.0, 1.0)),
        ("jpeg", "Recompressed as JPEG", crop_at(recompress(base, 70), 0.5, 0.5)),
        ("downscaled", "Shrunk to half size", crop_at(resize_short(half, RESIZE), 0.5, 0.5)),
    ]


def make_tiles(img):
    base = resize_short(img, CROP * 2)
    steps = [i / (GRID - 1) for i in range(GRID)]
    return [crop_at(base, fx, fy) for fy in steps for fx in steps]


class Detector:
    def __init__(self, model_path=MODEL_PATH, whole_path=WHOLE_PATH, thresholds_path=THRESHOLDS_PATH):
        self.close = load_network(model_path)
        self.whole = load_network(whole_path)
        self.thresholds = json.loads(Path(thresholds_path).read_text())

    def logits(self, images, overall):
        return np.array([run(self.close, to_array(i)) for i in images]) + overall

    def verdict(self, score, spread):
        t = self.thresholds
        if spread > t["max_spread"]:
            return "inconclusive"
        if score >= t["ai_at"]:
            return "likely_ai"
        if score <= t["human_at"]:
            return "likely_human"
        return "inconclusive"

    def analyze(self, img, regions=True):
        start = time.perf_counter()
        views = make_views(img)
        overall = run(self.whole, whole_array(img))
        scores = sigmoid(self.logits([v[2] for v in views], overall))
        score = float(scores.mean())
        spread = float(scores.max() - scores.min())
        result = {
            "score": score,
            "spread": spread,
            "verdict": self.verdict(score, spread),
            "thresholds": self.thresholds,
            "views": [
                {"id": v[0], "label": v[1], "score": float(s)}
                for v, s in zip(views, scores)
            ],
            "regions": None,
        }
        if regions:
            tiles = sigmoid(self.logits(make_tiles(img), overall))
            result["regions"] = {
                "rows": GRID,
                "cols": GRID,
                "scores": [float(s) for s in tiles],
            }
        result["inference_ms"] = round((time.perf_counter() - start) * 1000)
        return result
