import hashlib
import io
import random
import re
import sys
import tarfile
import time
import zipfile

import numpy as np
from PIL import Image

import fetch
import nets
import sources
from collect import decode
from common import DATA, cropped, edited, screenshot, social, standard
from artreal.detector import make_views, to_array

OUT = DATA / "final"
FIRST = DATA / "fresh"
CONDITIONS = {"original": lambda i: i, "standard": standard, "social": social, "screenshot": screenshot, "cropped": cropped, "edited": edited}
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def docci(count):
    with fetch.client.stream("GET", "https://storage.googleapis.com/docci/data/docci_images.tar.gz") as r:
        with tarfile.open(fileobj=io.BufferedReader(fetch.Pipe(r.iter_bytes(1 << 17))), mode="r|gz") as tar:
            for m in tar:
                if m.isfile() and m.name.endswith(".jpg"):
                    yield tar.extractfile(m).read(), m.name


def human_art(kind):
    with sources.FS.open(f"datasets/suxi123/Human-Art/images/2D_virtual_human/{kind}.zip", "rb", block_size=1 << 20) as f:
        z = zipfile.ZipFile(f)
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".png")))
        for n in random.Random(11).sample(names, len(names)):
            yield z.read(n), n


def civitai():
    repo = "ComplexDataLab/OpenFake"
    paths = sorted(x["path"] for x in fetch.get(f"{fetch.HF}/api/datasets/{repo}/tree/main/supplement/civitai/2026-11").json())
    seen = {}
    for p in paths[1::2]:
        for batch in sources.table(repo, p).iter_batches(batch_size=16, columns=["image", "type", "nsfw_score", "base_model"]):
            for r in batch.to_pylist():
                name = r["base_model"] or "unknown"
                if r["type"] == "civitai_image" and r["nsfw_score"] is not None and r["nsfw_score"] < 0.1 and seen.get(name, 0) < 40:
                    seen[name] = seen.get(name, 0) + 1
                    yield r["image"]["bytes"], name
            break


def judge():
    repo = "AIMultiple/text-to-image-judge-train01"
    names = fetch.tree(repo, "images")
    random.Random(12).shuffle(names)
    return sources.pull((f"{fetch.HF}/datasets/{repo}/resolve/main/{p}", p.split("/")[1]) for p in names)


def checklist():
    repo = "auteo/gpt-image-checklist-benchmark"
    names = [p for p in fetch.tree(repo, "images") if p.endswith(".png")]
    return sources.pull((f"{fetch.HF}/datasets/{repo}/resolve/main/{p}", p) for p in names)


def midjourney7():
    def keep(m):
        return str(m.get("model_version", "")).strip().lower() in ("7", "v7", "7.0")
    return sources.tars("wafflefan/felix-midjourney-archive", [f"data/shard-{i:05d}.tar" for i in range(20, 80)], 15, keep)


FINAL = {
    "t-docci": (0, 250, lambda: docci(300)),
    "t-digital": (0, 250, lambda: human_art("digital_art")),
    "t-sketch": (0, 50, lambda: human_art("sketch")),
    "t-watercolor": (0, 50, lambda: human_art("watercolor")),
    "t-ink": (0, 50, lambda: human_art("ink_painting")),
    "t-civitai": (1, 300, civitai),
    "t-judge": (1, 180, judge),
    "t-checklist": (1, 60, checklist),
    "t-midjourney7": (1, 100, midjourney7),
}


RIVAL = {"original", "standard", "social"}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    forensic, vision = nets.load()
    swin = nets.ort.InferenceSession(str(DATA / "candidates" / "openfake-swin.onnx"), providers=forensic.session.get_providers()[:1])
    earlier = {s for f in FIRST.glob("*.npz") for s in np.load(f)["sha"]}
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
    for key in sys.argv[1].split(","):
        label, count, source = FINAL[key]
        close, wide, rival, shas, notes, start = [], [], [], [], [], time.time()
        for data, note in source():
            sha = hashlib.sha256(data).hexdigest()
            img = decode(data) if sha not in shas and sha not in earlier else None
            if img is None:
                continue
            a, b, c = [], [], []
            for condition, change in CONDITIONS.items():
                v = change(img)
                a.append([forensic(to_array(x[2])) for x in make_views(v)])
                b.append(vision(nets.whole(v)))
                if condition not in RIVAL:
                    c.append(np.nan)
                    continue
                x = ((np.asarray(v.resize((256, 256), Image.BICUBIC), np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
                c.append(float(swin.run(None, {"pixel_values": x, "video": np.zeros(1, bool)})[0].ravel()[0]))
            close.append(a), wide.append(b), rival.append(c), shas.append(sha), notes.append(str(note)[:80])
            thumb = img.copy()
            thumb.thumbnail((160, 160))
            thumb.save(OUT / f"{key}-{len(shas):03d}.jpg", quality=70)
            if len(shas) >= min(count, limit):
                break
        name = key if limit > 10**6 else f"try-{key}"
        np.savez_compressed(OUT / f"{name}.npz", close=np.asarray(close, np.float16), wide=np.asarray(wide, np.float16), swin=np.array(rival), sha=np.array(shas), note=np.array(notes), y=label)
        print(key, label, len(shas), f"{time.time() - start:.0f}s", sorted(set(notes))[:12] if label else "", flush=True)
