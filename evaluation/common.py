import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from artreal.detector import resize_short

DATA = ROOT / "data"
Image.MAX_IMAGE_PIXELS = 120_000_000


def jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def standard(img):
    return jpeg(resize_short(img, 768) if min(img.size) > 768 else img, 90)


def social(img):
    return jpeg(resize_short(img, 540) if min(img.size) > 540 else img, 70)


def cropped(img):
    w, h = img.size
    return img.crop((int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)))


def screenshot(img):
    shot = img.copy()
    shot.thumbnail((1080, 1400), Image.BILINEAR)
    page = Image.new("RGB", (shot.width + 80, shot.height + 240), (250, 250, 250))
    page.paste(shot, (40, 160))
    return page


def edited(img):
    out = ImageOps.autocontrast(img, cutoff=1)
    out = ImageEnhance.Color(out).enhance(1.35)
    out = ImageEnhance.Contrast(out).enhance(1.15)
    return ImageEnhance.Sharpness(out).enhance(1.8)


CONDITIONS = {
    "original": lambda i: i,
    "standard": standard,
    "social": social,
    "cropped": cropped,
    "screenshot": screenshot,
    "edited": edited,
}


def load_rows(split):
    rows = []
    for path in sorted((DATA / "manifests").glob("*.json")):
        rows += [r for r in json.loads(path.read_text(encoding="utf-8")) if r["split"] == split]
    return rows
