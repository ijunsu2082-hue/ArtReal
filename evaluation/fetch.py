import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"
HF = "https://huggingface.co"
ROWS = "https://datasets-server.huggingface.co/rows"
TESSERA = "tensorkelechi/tessera-human-art-200k"
client = httpx.Client(timeout=90, follow_redirects=True)
LOOKALIKE = re.compile(
    r"oil paint|watercolou?r|pencil|charcoal|sketch|impasto|gouache|ink wash|pastel|"
    r"impressionis|renaissance|baroque|brushstroke|acrylic|etching|woodcut|fresco|canvas",
    re.I,
)


class Pipe(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = chunks
        self.left = b""

    def readable(self):
        return True

    def readinto(self, buf):
        while not self.left:
            try:
                self.left = next(self.chunks)
            except StopIteration:
                return 0
        n = min(len(buf), len(self.left))
        buf[:n] = self.left[:n]
        self.left = self.left[n:]
        return n


def get(url, **kw):
    for attempt in range(6):
        r = client.get(url, **kw)
        if r.status_code not in (429, 500, 502, 503):
            r.raise_for_status()
            return r
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def tree(repo, path=""):
    out, url = [], f"{HF}/api/datasets/{repo}/tree/main/{path}?recursive=true&limit=1000"
    while url and len(out) < 6000:
        r = get(url)
        out += [x["path"] for x in r.json() if x["type"] == "file"]
        url = r.links.get("next", {}).get("url")
    return sorted(out)


def tar_samples(repo, path):
    pending = {}
    with client.stream("GET", f"{HF}/datasets/{repo}/resolve/main/{path}") as r:
        r.raise_for_status()
        with tarfile.open(fileobj=io.BufferedReader(Pipe(r.iter_bytes(1 << 17))), mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                stem, ext = m.name.rsplit(".", 1)
                sample = pending.setdefault(stem, {})
                sample[ext.lower()] = tar.extractfile(m).read()
                image = next((sample[e] for e in ("jpg", "jpeg", "png", "webp") if e in sample), None)
                if image and ("json" in sample or "txt" in sample):
                    meta = json.loads(sample["json"]) if "json" in sample else {}
                    meta["text"] = sample.get("txt", b"").decode("utf-8", "replace")
                    yield image, meta
                    pending.pop(stem)


class Store:
    def __init__(self, name):
        self.name = name
        self.rows = []
        (DATA / "images").mkdir(parents=True, exist_ok=True)
        (DATA / "manifests").mkdir(parents=True, exist_ok=True)

    def add(self, data, **row):
        try:
            img = Image.open(io.BytesIO(data))
            fmt, size = img.format.lower(), img.size
        except Exception:
            return False
        if min(size) < 256:
            return False
        sha = hashlib.sha256(data).hexdigest()
        path = DATA / "images" / f"{self.name}-{sha[:16]}.{fmt}"
        path.write_bytes(data)
        self.rows.append(
            {"file": path.name, "sha256": sha, "width": size[0], "height": size[1], "source": self.name} | row
        )
        return True

    def save(self):
        out = DATA / "manifests" / f"{self.name}.json"
        out.write_text(json.dumps(self.rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(self.name, len(self.rows), flush=True)


def tessera(name, config, shards, split, group, institutions, count):
    store = Store(name)
    paths = tree(TESSERA, f"data/{config}")
    for i in shards:
        for data, meta in tar_samples(TESSERA, paths[i]):
            origin = str(meta.get("source") or meta.get("source_name") or "")
            if institutions and origin not in institutions:
                continue
            store.add(
                data, label=0, split=split, group=group, generator=None, origin=origin,
                title=str(meta.get("title", ""))[:120], artist=str(meta.get("artist", ""))[:80],
                license=str(meta.get("license", "")), url=str(meta.get("source_url") or meta.get("url") or ""), provenance=str(meta.get("provenance", "")),
            )
            if len(store.rows) >= count:
                return store.save()
    store.save()


def tar_ai(name, repo, shard, split, group, generator, count, match=None):
    store = Store(name)
    tars = [p for p in tree(repo) if p.endswith(".tar")]
    for i in [shard] if isinstance(shard, int) else shard:
        for data, meta in tar_samples(repo, tars[i]):
            prompt = meta["text"] or str(meta.get("caption", ""))
            if match and not match.search(prompt):
                continue
            store.add(data, label=1, split=split, group=group, generator=generator, prompt=prompt[:200], url=f"{HF}/datasets/{repo}")
            if len(store.rows) >= count:
                return store.save()
    store.save()


def files_ai(name, repo, split, group, generator, count, license):
    store = Store(name)
    paths = [p for p in tree(repo) if p.lower().endswith((".png", ".jpg", ".webp"))]
    step = max(1, len(paths) // count)
    urls = [f"{HF}/datasets/{repo}/resolve/main/{p}" for p in paths[::step][:count]]
    with ThreadPoolExecutor(4) as pool:
        for url, r in zip(urls, pool.map(get, urls)):
            store.add(r.content, label=1, split=split, group=group, generator=generator, license=license, url=url)
    store.save()


def rows_ai(name, repo, split, group, generator, count, license, stride=1):
    store = Store(name)
    offset = 0
    while len(store.rows) < count:
        page = get(ROWS, params={"dataset": repo, "config": "default", "split": "train", "offset": offset, "length": 100}).json()["rows"]
        if not page:
            break
        page = page[::stride][: count - len(store.rows)]
        with ThreadPoolExecutor(4) as pool:
            for x, r in zip(page, pool.map(get, [x["row"]["image"]["src"] for x in page])):
                row = x["row"]
                store.add(
                    r.content, label=1, split=split, group=row.get("category") or group, generator=generator,
                    prompt=str(row.get("prompt", ""))[:200], license=license, url=f"{HF}/datasets/{repo}",
                )
        offset += 100
    store.save()


NEW_MODELS = re.compile(r"flux.?3|gpt.?image.?2\.[56]|ideogram.?4|seedream.?5\.[1-9]|recraft.?v?4|nano.?banana.?3|midjourney.?(v?7|v?8)|imagen.?5|hidream.?o1|krea|reve|grok", re.I)


def rapidata(count):
    repo = "Rapidata/text-to-image-human-feedback-benchmark"
    store = Store("test-newest")
    per_model = {}

    def row(offset):
        try:
            return get(ROWS, params={"dataset": repo, "config": "default", "split": "train", "offset": offset, "length": 1}).json()["rows"][0]["row"]
        except Exception:
            return None

    offsets = [int(932000 * i / 260) + 7 for i in range(260)]
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(row, offsets):
            for side in ("1", "2"):
                if not r or len(store.rows) >= count:
                    continue
                model = r["model" + side]
                if not NEW_MODELS.search(model) or per_model.get(model, 0) >= 12:
                    continue
                per_model[model] = per_model.get(model, 0) + 1
                store.add(
                    get(r["image" + side]["src"]).content, label=1, split="test", group="Newest generators",
                    generator=model, prompt=str(r["prompt"])[:200], license="CC BY 4.0", url=f"{HF}/datasets/{repo}",
                )
    print(per_model)
    store.save()


def art50():
    repo = "calmrocks/art50-deepfake-golden-set"
    paths = [p for p in tree(repo) if p.startswith("original/")]
    meta_path = next(p for p in paths if p.endswith("metadata.csv"))
    base = meta_path.rsplit("/", 1)[0]
    meta = list(csv.DictReader(io.StringIO(get(f"{HF}/datasets/{repo}/resolve/main/{meta_path}").text)))
    store = Store("art50")
    urls = [f"{HF}/datasets/{repo}/resolve/main/{base}/{m['file_name']}" for m in meta]
    with ThreadPoolExecutor(4) as pool:
        for m, r in zip(meta, pool.map(get, urls)):
            fake = m["label"] == "fake"
            partial = m["method"] == "C"
            store.add(
                r.content, label=int(fake), split="partial" if partial else "test",
                group="AI-edited photo" if partial else ("Photorealistic AI" if fake else "Modern photo"),
                generator=m["generator"] if fake else None, license=m["license"], artist=m["author"],
                title=m["title"], url=m["source_page"],
            )
    store.save()


def peppercarrot():
    root = "https://www.peppercarrot.com/0_sources/"
    store = Store("peppercarrot")
    episodes = [e for e in re.findall(r'href="(ep(\d+)[^"/]*)/"', get(root).text) if int(e[1]) <= 34]
    for name, _ in episodes:
        listing = f"{root}{name}/low-res/gfx-only/"
        try:
            pages = re.findall(r'href="([^"]+\.jpg)"', get(listing).text)
        except httpx.HTTPStatusError:
            continue
        for page in [p for p in pages if p.endswith("P03.jpg")][:1]:
            store.add(
                get(listing + page).content, label=0, split="test", group="Digital painting", generator=None,
                artist="David Revoy", title=name, license="CC BY 4.0", url=listing + page,
            )
            time.sleep(0.5)
    store.save()


DEV_MUSEUMS = {"cleveland", "nga", "nypl"}
TEST_MUSEUMS = {"rijks", "smithsonian_chndm", "met"}
SOURCES = {
    "dev-art": lambda: tessera("dev-art", "art", [40, 41], "dev", "Traditional art", DEV_MUSEUMS, 60),
    "dev-design": lambda: tessera("dev-design", "design", [0, 1], "dev", "Illustration and print", DEV_MUSEUMS, 40),
    "dev-photo": lambda: tessera("dev-photo", "post-train", [10, 11], "dev", "Photography", {"commons"}, 70),
    "test-art": lambda: tessera("test-art", "art", [156, 160], "test", "Traditional art", TEST_MUSEUMS, 80),
    "test-design": lambda: tessera("test-design", "design", [50, 51], "test", "Illustration and print", TEST_MUSEUMS, 50),
    "test-photo": lambda: tessera("test-photo", "post-train", [54], "test", "Photography", {"commons"}, 60),
    "test-featured": lambda: tessera("test-featured", "post-train", [40], "test", "Photography", {"commons"}, 40),
    "test-historic": lambda: tessera("test-historic", "photography", [58], "test", "Historic photograph", {"rijks"}, 20),
    "peppercarrot": peppercarrot,
    "art50": art50,
    "test-newest": lambda: rapidata(100),
    "dev-qwen": lambda: tar_ai("dev-qwen", "webshart/qwen-image-2.1-generated-images", 0, "dev", "Mixed AI", "qwen-image-2.1", 60),
    "dev-gptimage": lambda: tar_ai("dev-gptimage", "Isaacwang/blip3o-60k-gpt-image-2.5", 0, "dev", "Mixed AI", "gpt-image-2.5", 60),
    "dev-faces": lambda: rows_ai("dev-faces", "agentlans/FLUX.2-klein-4B-faces", "dev", "AI portrait", "flux.2-klein-4b", 30, "CC BY 4.0", 10),
    "dev-storybook": lambda: files_ai("dev-storybook", "neonforestmist/GPT_Storybook_Anime_Style_Images", "dev", "AI illustration", "gpt-image", 30, "Apache-2.0"),
    "test-nanobanana3": lambda: rows_ai("test-nanobanana3", "viralio/nano-banana-3-prompts", "test", "Mixed AI", "nano-banana-3", 99, "CC BY 4.0"),
    "test-flux2": lambda: rows_ai("test-flux2", "agentlans/FLUX.2-klein-4B-stock-photos", "test", "Photorealistic AI", "flux.2-klein-4b", 50, "CC0 1.0", 4),
    "test-ideogram": lambda: rows_ai("test-ideogram", "sayakpaul/ideogram46-optims", "test", "AI illustration", "ideogram-4.6", 4, ""),
    "test-watercolor": lambda: files_ai("test-watercolor", "neonforestmist/GPT_Watercolor_Anime_Style_Images", "test", "AI painting, human-like", "gpt-image", 30, "Apache-2.0"),
    "test-glass": lambda: files_ai("test-glass", "neonforestmist/GPT_Glass_Art_Style_Images", "test", "AI illustration", "gpt-image", 20, "Apache-2.0"),
    "test-lookalike-gpt": lambda: tar_ai("test-lookalike-gpt", "Isaacwang/blip3o-60k-gpt-image-2.5", [3], "test", "AI painting, human-like", "gpt-image-2.5", 40, LOOKALIKE),
    "test-lookalike-qwen": lambda: tar_ai("test-lookalike-qwen", "webshart/qwen-image-2.1-generated-images", [1, 2], "test", "AI painting, human-like", "qwen-image-2.1", 30, LOOKALIKE),
}

if __name__ == "__main__":
    for key in sys.argv[1:] or SOURCES:
        SOURCES[key]()
