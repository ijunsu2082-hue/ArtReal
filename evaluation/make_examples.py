import io
import json
import re
from pathlib import Path

from PIL import Image

import fetch

OUT = Path(__file__).resolve().parent.parent / "examples"
FREE = re.compile(r"cc0|public domain|no known", re.I)


def save(name, data, **info):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((1200, 1200), Image.LANCZOS)
    img.save(OUT / f"{name}.jpg", "JPEG", quality=92)
    return {"file": f"{name}.jpg"} | info


def human(name, path, nth, keep):
    seen = 0
    for data, meta in fetch.tar_samples(fetch.TESSERA, path):
        if FREE.search(str(meta.get("license", ""))) and keep(meta):
            seen += 1
            if seen == nth:
                credit = f"{meta.get('artist') or 'Unknown artist'}, {meta.get('date', '')}".strip(", ")
                return save(name, data, title=meta["title"][:80], truth="human", credit=credit[:120], license=meta["license"], source_url=meta["source_url"])


def ai_file(name, repo, index, title, license):
    path = [p for p in fetch.tree(repo) if p.lower().endswith((".png", ".jpg", ".webp"))][index]
    url = f"{fetch.HF}/datasets/{repo}/resolve/main/{path}"
    return save(name, fetch.get(url).content, title=title, truth="ai", credit=f"Generated with GPT Image, {repo.split('/')[0]}", license=license, source_url=f"{fetch.HF}/datasets/{repo}")


def revoy():
    root = "https://www.peppercarrot.com/0_sources/ep10_Summer-Special/low-res/gfx-only/"
    page = re.findall(r'href="([^"]+\.jpg)"', fetch.get(root).text)[3]
    return save("human-digital-painting", fetch.get(root + page).content, title="Pepper&Carrot, episode 10", truth="human", credit="David Revoy, 2015", license="CC BY 4.0", source_url="https://www.peppercarrot.com")


def flux():
    row = fetch.get(fetch.ROWS, params={"dataset": "agentlans/FLUX.2-klein-4B-stock-photos", "config": "default", "split": "train", "offset": 3001, "length": 1}).json()["rows"][0]["row"]
    return save("ai-photo", fetch.get(row["image"]["src"]).content, title="AI-generated stock photo", truth="ai", credit="Generated with FLUX.2 klein 4B, agentlans", license="CC0 1.0", source_url="https://huggingface.co/datasets/agentlans/FLUX.2-klein-4B-stock-photos")


JOBS = [
    lambda: human("human-painting", "data/art/00135.tar", 3, lambda m: "oil" in str(m.get("medium", "")).lower() or "paint" in str(m.get("medium", "")).lower()),
    lambda: ai_file("ai-watercolor", "neonforestmist/GPT_Watercolor_Anime_Style_Images", 101, "AI-generated watercolor", "Apache-2.0"),
    lambda: human("human-photo", "data/post-train/00053.tar", 3, lambda m: m.get("source") == "commons"),
    flux,
    revoy,
    lambda: ai_file("ai-glass-art", "neonforestmist/GPT_Glass_Art_Style_Images", 101, "AI-generated glass art", "Apache-2.0"),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    items = []
    for job in JOBS:
        try:
            items.append(job())
            print(items[-1])
        except Exception as e:
            print("FAILED", repr(e)[:200])
    (OUT / "examples.json").write_text(json.dumps([i for i in items if i], indent=1, ensure_ascii=False), encoding="utf-8")
