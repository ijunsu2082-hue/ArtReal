import csv
import io
import random
import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

import fetch

HELD_OUT = re.compile(r"reve|recraft|mai|muse|minimax|midjourney.?v?7", re.I)
FS = HfFileSystem(token=False)


def table(repo, file):
    handle = FS.open(f"datasets/{repo}/{file}", "rb", block_size=1 << 20)
    return pq.ParquetFile(handle, buffer_size=1 << 20, pre_buffer=False)


def download(url):
    try:
        r = fetch.client.get(url, timeout=20, follow_redirects=True)
        return r.content if r.status_code == 200 and len(r.content) < 25_000_000 else None
    except Exception:
        return None


def pull(links):
    links = iter(links)
    with ThreadPoolExecutor(6) as pool:
        while True:
            chunk = [x for _, x in zip(range(12), links)]
            if not chunk:
                return
            for data, (_, note) in zip(pool.map(lambda c: download(c[0]), chunk), chunk):
                if data:
                    yield data, note


def unsplash():
    def links():
        seen = Counter()
        for part in range(3):
            t = table("1aurent/unsplash-lite", f"data/train-0000{part}-of-00003.parquet")
            for g in range(t.num_row_groups):
                rows = t.read_row_group(g, columns=["photo.image_url", "photo.submitted_at", "exif.camera_make", "photographer.username"]).to_pylist()
                random.Random(g).shuffle(rows)
                for r in rows:
                    who = r["photographer"]["username"]
                    if r["exif"]["camera_make"] and str(r["photo"]["submitted_at"]) < "2022-06" and seen[who] < 3:
                        seen[who] += 1
                        yield r["photo"]["image_url"] + "?w=2048&q=90&fm=jpg", who
    return pull(links())


def phones():
    text = fetch.get(f"{fetch.HF}/datasets/laionmobile/laion-mobile/resolve/main/metadata/eval_sample_metadata.csv").text
    rows = [r for r in csv.DictReader(io.StringIO(text)) if r["make"] and re.match(r"20(1[5-9]|2[01])", r["datetime"])]
    random.Random(1).shuffle(rows)
    hosts = Counter()

    def links():
        for r in rows:
            host = r["url"].split("/")[2] if r["url"].startswith("http") else ""
            if host and hosts[host] < 200:
                hosts[host] += 1
                yield r["url"], f"{r['make']} {r['model']}"
    return pull(links())


def tars(repo, paths, each, keep):
    for path in paths:
        n = 0
        for data, meta in fetch.tar_samples(repo, path):
            if keep(meta):
                n += 1
                yield data, path
            if n >= each:
                break


def flickr():
    def keep(m):
        ids = re.findall(r"\d{9,}", str(m.get("caption", "")) + str(m.get("key", "")))
        return bool(ids) and 16_500_000_000 <= int(ids[0]) <= 52_000_000_000
    return tars("drawthingsai/megalith-10m", [f"{i:05d}.tar" for i in range(40, 940, 90)], 200, keep)


def pxhere():
    def keep(m):
        camera = str((m.get("exif_info") or {}).get("camera_model", "")).lower()
        year = re.search(r"20\d\d", str(m.get("uploaded", "")))
        return bool(camera) and "unknown" not in camera and bool(year) and int(year[0]) < 2022
    return tars("nyuuzyou/pxhere", [f"pxhere-{i:06d}.tar" for i in range(300, 1000, 70)], 120, keep)


def domainnet():
    want, left = {0: "clipart", 2: "painting", 5: "sketch"}, Counter({0: 400, 2: 700, 5: 500})
    for part in range(3):
        t = table("wltjr1007/DomainNet", f"data/train-0000{part}-of-00003.parquet")
        order = list(range(t.num_row_groups))
        random.Random(part).shuffle(order)
        col = [t.metadata.schema.column(i).path for i in range(t.metadata.num_columns)].index("domain")
        for g in order:
            s = t.metadata.row_group(g).column(col).statistics
            if s and not any(s.min <= d <= s.max and left[d] > 0 for d in want):
                continue
            for r in t.read_row_group(g, columns=["image", "domain"]).to_pylist()[::4]:
                if left[r["domain"]] > 0:
                    left[r["domain"]] -= 1
                    yield r["image"]["bytes"], want[r["domain"]]


def sketches():
    with FS.open("datasets/songweig/imagenet_sketch/data/ImageNet-Sketch.zip", "rb", block_size=1 << 20) as f:
        z = zipfile.ZipFile(f)
        names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        for n in random.Random(2).sample(names, 1100):
            yield z.read(n), n.split("/")[-2]


def rapidata(part, parts=3):
    files = sorted(p for p in fetch.tree("Rapidata/text-to-image-human-feedback-benchmark", "data") if p.endswith(".parquet"))
    count = Counter()
    for file in files[part * 3 :: max(1, len(files) // 240)][part::parts]:
        rows = next(table("Rapidata/text-to-image-human-feedback-benchmark", file).iter_batches(batch_size=12, columns=["image1", "image2", "model1", "model2"])).to_pylist()
        for r in rows:
            for k in "12":
                model = r[f"model{k}"]
                if not HELD_OUT.search(model) and count[model] < 100 // parts:
                    count[model] += 1
                    yield r[f"image{k}"]["bytes"], model


def parquet(repo, shards, each, note):
    for s in shards:
        n = 0
        for batch in table(repo, s).iter_batches(batch_size=4, columns=["image", note] if note else ["image"]):
            for r in batch.to_pylist():
                n += 1
                yield r["image"]["bytes"], r[note] if note else repo
            if n >= each:
                break


def files(repo, count, path="", skip=None):
    names = [p for p in fetch.tree(repo, path) if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) and not (skip and skip in p)]
    random.Random(3).shuffle(names)
    return pull((f"{fetch.HF}/datasets/{repo}/resolve/main/{p}", p) for p in names[:count])


def midjourney():
    def keep(m):
        return bool(re.search(r"6|niji", str(m.get("model_version", "")), re.I))
    return tars("wafflefan/felix-midjourney-archive", [f"data/shard-{i:05d}.tar" for i in range(8)], 110, keep)


TRAIN = {
    "h-unsplash": (0, 3000, unsplash),
    "h-phones": (0, 2500, phones),
    "h-flickr": (0, 1500, flickr),
    "h-pxhere": (0, 900, pxhere),
    "h-domainnet": (0, 1500, domainnet),
    "h-sketches": (0, 1000, sketches),
    "a-rapidata-0": (1, 1700, lambda: rapidata(0)),
    "a-rapidata-1": (1, 1700, lambda: rapidata(1)),
    "a-rapidata-2": (1, 1700, lambda: rapidata(2)),
    "a-gptimages": (1, 1800, lambda: files("winrisef/gpt-generated-image-collection", 1900, "images/GPT/batches", "-4K")),
    "a-krea": (1, 900, lambda: parquet("tensorkelechi/krea2-style-refs-k1", [f"data/train-0000{i}-of-00006.parquet" for i in range(6)], 150, "category")),
    "a-hidream": (1, 700, lambda: files("newsletter/HiDream-I1-Artists", 750)),
    "a-zimage": (1, 800, lambda: parquet("kaupane/z-image-turbo-gen", [f"data/train-{i:05d}-of-00032.parquet" for i in range(0, 32, 3)], 75, "style")),
    "a-nanobanana": (1, 500, lambda: parquet("kaupane/nano-banana-pro-gen", [f"data/train-0000{i}-of-00005.parquet" for i in range(5)], 100, None)),
    "a-flux2": (1, 600, lambda: files("FredyRivera-dev/Flux2-Image", 650)),
    "a-midjourney": (1, 700, midjourney),
}

if __name__ == "__main__":
    import museums
    import nets
    from collect import collect

    networks = nets.load()

    everything = TRAIN | museums.ALL

    def work(key):
        label, count, source = everything[key]
        try:
            collect(key, label, source(), count, networks)
        except Exception as e:
            print(key, "FAILED", repr(e)[:200], flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, sys.argv[1:] or everything))
