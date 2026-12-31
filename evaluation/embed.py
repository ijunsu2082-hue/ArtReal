import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import networks
from common import CONDITIONS, DATA, load_rows
from artreal.detector import make_views, to_array


def main(split, condition, seconds):
    out = DATA / "embeddings" / f"{split}-{condition}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    files, feats, logits = [], [], []
    if out.exists():
        d = np.load(out)
        files, feats, logits = list(d["files"]), list(d["feats"]), list(d["logits"])
    nets = networks()
    done, start = set(files), time.time()
    todo = [r for r in load_rows(split) if r["file"] not in done]
    for row in todo:
        if time.time() - start > seconds:
            break
        img = ImageOps.exif_transpose(Image.open(DATA / "images" / row["file"])).convert("RGB")
        f, l = [], []
        for view in make_views(CONDITIONS[condition](img)):
            x = to_array(view[2])[None]
            pair = [s.run(None, {n: x}) for s, n in nets]
            f.append(np.concatenate([np.asarray(p[1], np.float32).ravel() for p in pair]))
            l.append([p[0].item() for p in pair])
        files.append(row["file"])
        feats.append(f)
        logits.append(l)
    np.savez_compressed(out, files=np.array(files), feats=np.asarray(feats, np.float32), logits=np.asarray(logits, np.float32))
    print(split, condition, f"{len(files)} done, {len(load_rows(split)) - len(files)} left, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
