import sys
import time

import numpy as np
from PIL import Image, ImageOps

import nets
from artreal.detector import make_views, to_array
from common import CONDITIONS, DATA, load_rows


def main(split, condition):
    forensic, vision = nets.load()
    files, close, wide, start = [], [], [], time.time()
    for r in load_rows(split):
        img = ImageOps.exif_transpose(Image.open(DATA / "images" / r["file"])).convert("RGB")
        img = CONDITIONS[condition](img)
        close.append([forensic(to_array(v[2])) for v in make_views(img)])
        wide.append(vision(nets.whole(img)))
        files.append(r["file"])
    (DATA / "practice").mkdir(exist_ok=True)
    np.savez(DATA / "practice" / f"{split}-{condition}.npz", files=np.array(files), close=np.asarray(close), wide=np.asarray(wide))
    print(split, condition, len(files), f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        main(*item.split(":"))
