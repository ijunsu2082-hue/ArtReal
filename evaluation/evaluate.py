import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import decide, head, load, sigmoid
from metrics import auc, wilson
from common import DATA, ROOT

SEEN = ("gpt-image", "qwen-image")
BASELINES = {"Community Forensics (threshold 0.5)": (1, 0.0), "Frontier Aug 2026 (its published threshold)": (0, 1.359375)}


def rate(mask):
    k, n = int(mask.sum()), len(mask)
    return {"rate": round(k / n, 4) if n else None, "count": k, "n": n, "ci95": wilson(k, n)}


def binary(y, flagged):
    tp, fp = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
    fn, tn = int((~flagged & (y == 1)).sum()), int((~flagged & (y == 0)).sum())
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "n": len(y), "accuracy": round((tp + tn) / len(y), 4), "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / max(p + r, 1e-9), 4), "false_positive_rate": round(fp / max(fp + tn, 1), 4),
        "false_negative_rate": round(fn / max(fn + tp, 1), 4), "false_positive_ci95": wilson(fp, fp + tn),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def three_way(y, verdict):
    human, ai = verdict[y == 0], verdict[y == 1]
    decided = verdict != "inconclusive"
    right = ((verdict == "likely_ai") & (y == 1)) | ((verdict == "likely_human") & (y == 0))
    return {
        "human_wrongly_flagged": rate(human == "likely_ai"), "human_cleared": rate(human == "likely_human"),
        "human_inconclusive": rate(human == "inconclusive"), "ai_caught": rate(ai == "likely_ai"),
        "ai_wrongly_cleared": rate(ai == "likely_human"), "ai_inconclusive": rate(ai == "inconclusive"),
        "accuracy_when_decided": rate(right[decided]), "share_decided": rate(decided),
    }


LOOKALIKE = ("AI painting, human-like", "Art styles", "Fantasy", "Characters")
HUMAN_ART = ("Digital art", "Digital painting", "Illustration and print", "Traditional art")
NOTES = [
    "Most human images wrongly called AI were modern photographs. AI images that slipped through were often ink drawings, pencil sketches and vintage-style paintings.",
    "Each image was checked at a matched size and compression, so file quality could not give the answer away. The detector's limits were set on different images and locked before this test.",
]


def verdict_row(name, verdict):
    return {"name": name, "n": len(verdict)} | {k: int((verdict == k).sum()) for k in ("likely_ai", "inconclusive", "likely_human")}


def cpu_time(rows, count=20):
    from PIL import Image, ImageOps
    from artreal.detector import Detector

    detector, times = Detector(), []
    for r in rows[:: max(1, len(rows) // count)][:count]:
        img = ImageOps.exif_transpose(Image.open(DATA / "images" / r["file"])).convert("RGB")
        times.append(detector.analyze(img)["inference_ms"])
    return round(float(np.mean(times)))


def main():
    w, b, block = head()
    t = json.loads((ROOT / "config" / "thresholds.json").read_text())
    out = {"primary_condition": "standard", "conditions": {}, "thresholds": t, "training": json.loads((ROOT / "evaluation" / "training.json").read_text())}
    for path in sorted((DATA / "embeddings").glob("test-*.npz")):
        condition = path.stem.split("-", 1)[1]
        rows, feats, logits = load("test", condition)
        y = np.array([r["label"] for r in rows])
        views = sigmoid(t["slope"] * (feats[:, :, block] @ w + b) + t["shift"])
        verdict, score, spread = decide(views, t)
        entry = binary(y, verdict == "likely_ai") | {"auc": round(auc(y, score), 4), "verdicts": three_way(y, verdict)}
        out["conditions"][condition] = entry
        if condition != "standard":
            continue
        out["metrics"] = binary(y, verdict == "likely_ai")
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[("human", r["group"])].append(i) if r["label"] == 0 else groups[("ai", r["generator"])].append(i)
        out["by_group"] = [
            {"truth": k[0], "name": k[1], "n": len(i), "likely_ai": int((verdict[i] == "likely_ai").sum()),
             "inconclusive": int((verdict[i] == "inconclusive").sum()), "likely_human": int((verdict[i] == "likely_human").sum())}
            for k, i in sorted(groups.items())
        ]
        unseen = np.array([r["label"] == 1 and not str(r["generator"]).lower().replace(" ", "-").startswith(SEEN) for r in rows])
        out["generators_never_trained_on"] = rate(verdict[unseen] == "likely_ai")
        out["baselines"] = {
            name: binary(y, logits[:, :, k].mean(1) >= cut) | {"auc": round(auc(y, logits[:, :, k].mean(1)), 4)}
            for name, (k, cut) in BASELINES.items() if k < logits.shape[2]
        }
        look = [i for i, r in enumerate(rows) if r["group"] in LOOKALIKE]
        out["human_lookalike_ai_art"] = three_way(y[look], verdict[look])["ai_caught"] | {
            "inconclusive": int((verdict[look] == "inconclusive").sum()), "wrongly_cleared": int((verdict[look] == "likely_human").sum())}
        art = np.array([r["label"] == 0 and r["group"] in HUMAN_ART for r in rows])
        out["human_art_wrongly_flagged"] = rate(verdict[art] == "likely_ai")
        out["summary"] = [
            verdict_row("Human art", verdict[art]), verdict_row("Human photographs", verdict[(y == 0) & ~art]),
            verdict_row("All AI images", verdict[y == 1]), verdict_row("AI art that can pass as human", verdict[look]),
        ]
        out["notes"] = NOTES
        out["metrics"]["mean_inference_ms"] = cpu_time(rows)
        with open(ROOT / "evaluation" / "per_image.csv", "w", newline="", encoding="utf-8") as f:
            c = csv.writer(f)
            c.writerow(["file", "truth", "group", "generator", "verdict", "score", "spread", "lookalike_set", "title_or_prompt", "source_url"])
            for i, r in enumerate(rows):
                c.writerow([r["file"], "ai" if r["label"] else "human", r["group"], r["generator"] or "", verdict[i], round(float(score[i]), 4),
                            round(float(spread[i]), 4), i in look, (r.get("prompt") or r.get("title") or "").replace("\n", " ")[:160], r.get("url", "")])
    rows, feats, _ = load("partial", "standard")
    verdict, _, _ = decide(sigmoid(t["slope"] * (feats[:, :, block] @ w + b) + t["shift"]), t)
    out["photos_partly_edited_with_ai"] = verdict_row("Real photos edited with AI", verdict)
    (ROOT / "evaluation" / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("metrics", "human_lookalike_ai_art", "generators_never_trained_on", "baselines", "by_group")}, indent=1))
    print({k: (v["auc"], v["recall"], v["false_positive_rate"], v["verdicts"]["ai_wrongly_cleared"]["rate"]) for k, v in out["conditions"].items()})


if __name__ == "__main__":
    main()
