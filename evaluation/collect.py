import hashlib
import io
import random
import shutil
import threading
import time
from queue import Queue

import numpy as np
from PIL import Image, ImageOps

import nets
from common import DATA, cropped, edited, jpeg, resize_short, screenshot, social, standard

OUT = DATA / "big"
SMALLEST = 320


def shrink(img, rng):
    side = rng.randint(400, 900)
    img = resize_short(img, side) if min(img.size) > side else img
    return jpeg(img, rng.randint(60, 95))


def random_crop(img, rng):
    w, h = img.size
    k = rng.uniform(0.55, 0.9)
    x, y = rng.uniform(0, 1 - k), rng.uniform(0, 1 - k)
    return img.crop((int(w * x), int(h * y), int(w * (x + k)), int(h * (y + k))))


def damage(img, rng):
    kind = rng.choice(["shrink", "shrink", "social", "screenshot", "crop", "edit"])
    if kind == "crop":
        img = random_crop(img, rng)
    elif kind == "edit":
        img = edited(img)
    elif kind == "screenshot":
        img = screenshot(img)
    elif kind == "social":
        img = social(img)
    return shrink(img, rng)


def decode(data):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return img if min(img.size) >= SMALLEST and max(img.size) <= 9000 and max(img.size) / min(img.size) <= 3 else None


def reader(source, queue):
    try:
        for item in source:
            queue.put(item)
    except Exception as e:
        print("source stopped:", repr(e)[:160], flush=True)
    queue.put(None)


def wait_for_disk():
    while shutil.disk_usage(DATA).free < 900_000_000:
        print("disk low, waiting", flush=True)
        time.sleep(60)


def save(out, label, close, wide, shas, notes):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(out, close=np.asarray(close), wide=np.asarray(wide), sha=np.array(shas), note=np.array(notes), y=label)


def collect(key, label, source, count, networks, seconds=1e9):
    out = OUT / f"{key}.npz"
    if out.exists():
        return print(key, "already done", flush=True)
    queue, rng = Queue(maxsize=4), random.Random(key)
    threading.Thread(target=reader, args=(source, queue), daemon=True).start()
    close, wide, shas, notes, start = [], [], [], [], time.time()
    while len(shas) < count and time.time() - start < seconds:
        item = queue.get()
        if item is None:
            break
        data, note = item
        sha = hashlib.sha256(data).hexdigest()
        if sha in shas:
            continue
        try:
            img = decode(data)
            if img is None:
                continue
            versions = [standard(img), damage(img, rng)]
            pairs = [nets.describe(v, *networks, spots=[(rng.random(), rng.random()), (rng.random(), rng.random())]) for v in versions]
        except Exception:
            continue
        close.append(np.stack([p[0] for p in pairs]))
        wide.append(np.stack([p[1] for p in pairs]))
        shas.append(sha)
        notes.append(str(note)[:80])
        if len(shas) % 100 == 0:
            wait_for_disk()
            save(OUT / f"{key}.part.npz", label, close, wide, shas, notes)
            print(key, len(shas), f"{time.time() - start:.0f}s", flush=True)
    if shas:
        save(out, label, close, wide, shas, notes)
        (OUT / f"{key}.part.npz").unlink(missing_ok=True)
    print(key, "done", label, len(shas), f"{time.time() - start:.0f}s", flush=True)
