import hashlib
import io
import json
import re
import zipfile
from datetime import datetime

import pyarrow as pa
from huggingface_hub import HfFileSystem
from PIL import Image, ImageOps

import fetch

SETS = ["OpenGameArt-CC0", "OpenGameArt-CC-BY-3.0", "OpenGameArt-CC-BY-4.0", "OpenGameArt-CC-BY-SA-3.0"]
EXCLUDED = re.compile(r"deevad|revoy", re.I)
SUBJECT = re.compile(r"paint|illustrat|portrait|background|landscape|concept|artwork|character art|splash|card art|wallpaper|scenery|matte|drawing|fantasy", re.I)
SKIP = re.compile(r"pixel|8-?bit|16-?bit|1-?bit|tile|sprite|icon|texture|vector|low.?poly|3d|render|stable.?diffusion|midjourney|\bai\b|generated|button|gui|font", re.I)
BEFORE = datetime(2022, 6, 1)
PER_AUTHOR = 6


def share(author):
    return int(hashlib.sha256(author.encode()).hexdigest(), 16) % 10


def kilobytes(text):
    m = re.match(r"([\d.]+)\s*(bytes|kb|mb)", text or "", re.I)
    return float(m[1]) * {"bytes": 0.001, "kb": 1, "mb": 1000}[m[2].lower()] if m else None


def matches(row, size):
    kb = kilobytes(row["size"])
    return kb is not None and abs(size / 1000 - kb) <= (60 if "mb" in row["size"].lower() else 0.2)


def part(name):
    low, high = {"test": (0, 2), "dev": (2, 5), "train": (5, 10)}[name]
    return [r for r in listing() if low <= share(r["author"]) < high]


def listing(kinds=("Concept_Art", "2D_Art")):
    found, used = [], {}
    for name in SETS:
        base = f"{fetch.HF}/datasets/nyuuzyou/{name}/resolve/main/"
        for kind in kinds:
            raw = pa.CompressedInputStream(pa.BufferReader(fetch.get(f"{base}{kind}.jsonl.zst").content), "zstd").read().decode()
            for line in raw.splitlines():
                m = json.loads(line)
                words = " ".join([m["title"], *m["tags"]])
                date = datetime.strptime(m["post_date"].split(" - ")[0], "%A, %B %d, %Y")
                if date >= BEFORE or EXCLUDED.search(m["author"] + m["title"] + (m["description"] or "")) or SKIP.search(words):
                    continue
                if kind == "2D_Art" and not SUBJECT.search(words):
                    continue
                for f in m["files"]:
                    if re.search(r"\.(png|jpe?g)$", f["name"], re.I) and used.get(m["author"], 0) < PER_AUTHOR:
                        used[m["author"]] = used.get(m["author"], 0) + 1
                        found.append(m | {"set": name, "kind": kind, "file": f["name"], "size": f["size"], "year": date.year})
    return found


def painting(data):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if min(img.size) < 440 or max(img.size) > 8000:
        return None
    if "A" in img.getbands() and img.getchannel("A").getextrema()[0] < 250:
        return None
    small = img.convert("RGB").resize((96, 96), Image.BILINEAR)
    return img.convert("RGB") if len(small.getcolors(9216) or []) > 2500 else None


def images(rows, count):
    fs, taken = HfFileSystem(token=False), 0
    groups = {}
    for r in rows:
        groups.setdefault((r["set"], r["kind"]), []).append(r)
    for (name, kind), members in groups.items():
        root = f"datasets/nyuuzyou/{name}/"
        wanted = {}
        for r in members:
            wanted.setdefault(r["file"], []).append(r)
        for path in sorted(p for p in fetch.tree(f"nyuuzyou/{name}") if p.startswith(kind) and p.endswith(".zip")):
            with fs.open(root + path, "rb", block_size=2 << 20) as handle, zipfile.ZipFile(handle) as archive:
                for info in archive.infolist():
                    r = next((x for x in wanted.get(info.filename.rsplit("/", 1)[-1], []) if matches(x, info.file_size)), None)
                    if r is None or not 60_000 < info.file_size < 15_000_000:
                        continue
                    data = archive.read(info)
                    try:
                        ok = painting(data)
                    except Exception:
                        continue
                    if ok is None:
                        continue
                    yield data, r
                    taken += 1
                    if taken >= count:
                        return


def collect(split, count):
    store = fetch.Store(f"{split}-digital")
    for data, r in images(part(split), count):
        store.add(
            data, label=0, split=split, group="Digital art", generator=None, origin="opengameart", title=r["title"][:120],
            artist=r["author"], license=", ".join(r["licenses"]), url=r["url"], provenance=f"Uploaded {r['year']}, before AI image generators were common",
        )
    store.save()


if __name__ == "__main__":
    import sys

    collect(sys.argv[1], int(sys.argv[2]))
