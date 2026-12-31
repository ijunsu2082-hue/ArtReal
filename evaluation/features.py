import io
import os
import random
import sys
import time
from pathlib import Path

if os.environ.get("ORT_PATH"):
    sys.path.insert(0, os.environ["ORT_PATH"])

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import digital_art
import fetch
from common import DATA, ROOT, cropped, social, standard
from artreal.detector import CROP, RESIZE, crop_at, resize_short, to_array

OUT = DATA / "features"
BASE_MODEL = f"{fetch.HF}/Thermostatic/community-forensics-frontier-detector-2026-08/resolve/main/community_forensics_frontier_fp16.onnx"


def with_features(path):
    model = onnx.load(str(path))
    graph = model.graph
    producer = {o: n for n in graph.node for o in n.output}
    node = producer[graph.output[0].name]
    while node.op_type != "Gemm":
        node = producer[node.input[0]]
    graph.output.append(onnx.helper.make_empty_tensor_value_info(node.input[0]))
    return model.SerializeToString(), graph.input[0].name


def session(path):
    data, name = with_features(path)
    opts = ort.SessionOptions()
    opts.log_severity_level = 4
    opts.add_free_dimension_override_by_name("batch", 1)
    gpu = "DmlExecutionProvider" in ort.get_available_providers()
    return ort.InferenceSession(data, opts, providers=["DmlExecutionProvider" if gpu else "CPUExecutionProvider"]), name


def networks():
    base, extra = ROOT / "models" / "frontier-2026-08.onnx", DATA / "commfor-static.onnx"
    if not base.exists():
        base.write_bytes(fetch.get(BASE_MODEL).content)
    return [session(p) for p in (base, extra) if p.exists()]


def crops(img, rng):
    std, soc = standard(img), social(img)
    raw = resize_short(img, RESIZE)
    return [
        crop_at(resize_short(std, RESIZE), 0.5, 0.5),
        crop_at(resize_short(std, RESIZE), rng.random(), rng.random()),
        crop_at(resize_short(soc, RESIZE), rng.random(), rng.random()),
        crop_at(raw, rng.random(), rng.random()),
        crop_at(resize_short(cropped(std), RESIZE), 0.5, 0.5),
    ]


def parquet_images(repo, file, columns, count, stride):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    with HfFileSystem(token=False).open(f"datasets/{repo}/{file}", "rb") as handle:
        table = pq.ParquetFile(handle)
        seen = 0
        for batch in table.iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist()[::stride]:
                for c in columns:
                    yield row[c]["bytes"]
                    seen += 1
                    if seen >= count:
                        return


def file_images(repo, count):
    paths = [p for p in fetch.tree(repo) if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    for p in paths[:: max(1, len(paths) // count)][:count]:
        yield fetch.get(f"{fetch.HF}/datasets/{repo}/resolve/main/{p}").content


def tar_images(repo, path, count, origin=None):
    seen = 0
    for data, meta in fetch.tar_samples(repo, path):
        if origin and meta.get("source") not in origin:
            continue
        yield data
        seen += 1
        if seen >= count:
            return


T = fetch.TESSERA
QWEN = "webshart/qwen-image-2.1-generated-images"
GPT = "Isaacwang/blip3o-60k-gpt-image-2.5"
PREF = "data-is-better-together/open-image-preferences-v1-binarized"
TRAIN = {
    "h-cleveland": (0, lambda: tar_images(T, "data/art/00141.tar", 180)),
    "h-nga": (0, lambda: tar_images(T, "data/art/00100.tar", 130, {"nga"})),
    "h-nypl": (0, lambda: tar_images(T, "data/design/00067.tar", 100)),
    "h-nga-photo": (0, lambda: tar_images(T, "data/photography/00076.tar", 60)),
    "h-loc": (0, lambda: tar_images(T, "data/photography/00025.tar", 50)),
    "h-commons-a": (0, lambda: tar_images(T, "data/post-train/00022.tar", 160, {"commons"})),
    "h-commons-b": (0, lambda: tar_images(T, "data/post-train/00028.tar", 180, {"commons"})),
    "h-digital": (0, lambda: (d for d, _ in digital_art.images(digital_art.part("train"), 260))),
    "a-gpt": (1, lambda: tar_images(GPT, "zimg-datamix-ft2i-20261004/data/gi25_v1/train/gi25-000005.tar", 230)),
    "a-qwen-tall": (1, lambda: tar_images(QWEN, "data/1152x2016/1152x2016-00000.tar", 90)),
    "a-qwen-wide": (1, lambda: tar_images(QWEN, "data/1344x768/1344x768-00000.tar", 90)),
    "a-qwen-square": (1, lambda: tar_images(QWEN, "data/1536x1536/1536x1536-00000.tar", 60)),
    "a-pref": (1, lambda: parquet_images(PREF, next(p for p in fetch.tree(PREF) if p.endswith(".parquet")), ["chosen", "rejected"], 240, 4)),
    "a-nbpro": (1, lambda: file_images("ash12321/nano-banana-pro-generated-1k", 90)),
    "a-seedream": (1, lambda: file_images("ash12321/seedream-4.5-generated-2k", 90)),
}


def extract(key, images, nets, rng):
    feats, start = [], time.time()
    for data in images:
        try:
            img = Image.open(io.BytesIO(data))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception:
            continue
        if min(img.size) < 256:
            continue
        rows = []
        for c in crops(img, rng):
            x = to_array(c)[None]
            rows.append(np.concatenate([np.asarray(s.run(None, {n: x})[1], np.float32).ravel() for s, n in nets]))
        feats.append(rows)
    return np.asarray(feats, np.float32)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    nets = networks()
    for key in sys.argv[1:] or TRAIN:
        label, source = TRAIN[key]
        start = time.time()
        try:
            x = extract(key, source(), nets, random.Random(key))
            np.savez_compressed(OUT / f"{key}.npz", x=x, y=label)
            print(key, x.shape, f"{time.time() - start:.0f}s", flush=True)
        except Exception as e:
            print(key, "FAILED", repr(e)[:200], flush=True)
