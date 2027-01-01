import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import CLOSE, decide, logits, sigmoid
from common import DATA, ROOT
from fresh import CONDITIONS
from metrics import auc, tpr_at_fpr, wilson

GROUPS = {
    "t-docci": "Photographs", "t-digital": "Digital art", "t-sketch": "Sketches", "t-watercolor": "Watercolor", "t-ink": "Ink painting",
    "t-civitai": "Community AI images", "t-judge": "New AI models", "t-checklist": "GPT Image", "t-midjourney7": "Midjourney 7",
}
NEVER_TRAINED = ("mai-image", "muse-image", "minimax")
FRONTIER_CUT = 1.359375
HISTORY = ROOT / "evaluation" / "history"
NOTES = [
    "Digital art is the weak spot. Almost every human image wrongly called AI was modern digital art, about 1 in 7 of those tested. Photographs, sketches, watercolors and ink paintings were almost never flagged.",
    "Each image was checked at a matched size and compression, so file quality could not give the answer away. The detector and its limits were locked before this test.",
]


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


def verdict_row(name, verdict):
    return {"name": name, "n": len(verdict)} | {k: int((verdict == k).sum()) for k in ("likely_ai", "inconclusive", "likely_human")}


def gather():
    used = {s for f in (DATA / "big").glob("*.npz") for s in np.load(f)["sha"]}
    used |= {r["sha256"] for f in (DATA / "manifests").glob("*.json") for r in json.loads(f.read_text(encoding="utf-8"))}
    close, wide, swin, y, group, note, sha = [], [], [], [], [], [], []
    for key, name in GROUPS.items():
        d = np.load(DATA / "final" / f"{key}.npz")
        keep = [i for i, s in enumerate(d["sha"]) if s not in used]
        used.update(d["sha"])
        if len(keep) < len(d["sha"]):
            print(key, "dropped as already used:", len(d["sha"]) - len(keep))
        close.append(d["close"][keep].astype(np.float32))
        wide.append(d["wide"][keep].astype(np.float32))
        swin.append(d["swin"][keep])
        y += [int(d["y"])] * len(keep)
        group += [name] * len(keep)
        note += list(d["note"][keep])
        sha += list(d["sha"][keep])
    return np.concatenate(close), np.concatenate(wide), np.concatenate(swin), np.array(y), np.array(group), np.array(note), sha


def frontier_head():
    import onnx
    from nets import FORENSIC

    t = {i.name: onnx.numpy_helper.to_array(i) for i in onnx.load(str(FORENSIC)).graph.initializer if i.name.startswith("wrapped.head.")}
    return t["wrapped.head.weight"].ravel().astype(np.float32), float(t["wrapped.head.bias"].ravel()[0])


def main():
    close, wide, swin, y, group, note, sha = gather()
    head = np.load(ROOT / "models" / "artreal-head.npz")
    t = json.loads((ROOT / "config" / "thresholds.json").read_text())
    old, old_t = np.load(HISTORY / "first-head.npz"), json.loads((HISTORY / "first-limits.json").read_text())
    fw, fb = frontier_head()
    out = {"primary_condition": "standard", "conditions": {}, "thresholds": t}
    for c, condition in enumerate(CONDITIONS):
        views = sigmoid(t["slope"] * logits(close[:, c], wide[:, c], head["weight"], float(head["bias"])) + t["shift"])
        verdict, score, spread = decide(views, t)
        out["conditions"][condition] = binary(y, verdict == "likely_ai") | {"auc": round(auc(y, score), 4), "verdicts": three_way(y, verdict)}
        if condition != "standard":
            continue
        out["metrics"] = binary(y, verdict == "likely_ai")
        first = sigmoid(old_t["slope"] * (close[:, c, :, :384] @ old["weight"] + old["bias"]) + old_t["shift"])
        first_verdict, first_score, _ = decide(first, old_t)
        second, second_t = np.load(HISTORY / "second-head.npz"), json.loads((HISTORY / "second-limits.json").read_text())
        second_verdict, second_score, _ = decide(sigmoid(second_t["slope"] * logits(close[:, c], wide[:, c], second["weight"], float(second["bias"])) + second_t["shift"]), second_t)
        frontier = (close[:, c, 0, :384] @ fw) + fb
        rivals = {"ArtReal, first version": (first_score, first_verdict == "likely_ai"), "ArtReal, second version": (second_score, second_verdict == "likely_ai"), "Frontier Aug 2026": (frontier, frontier >= FRONTIER_CUT), "OpenFake SwinV2": (swin[:, c], swin[:, c] >= 0)}
        out["baselines"] = {k: binary(y, flag) | {"auc": round(auc(y, s), 4)} for k, (s, flag) in rivals.items()}
        out["same_false_alarms"] = {
            k: {str(z): round(tpr_at_fpr(y, s, z)[0], 4) for z in (0.01, 0.02, 0.05)}
            for k, s in {"ArtReal": score, **{k: v[0] for k, v in rivals.items()}}.items()
        }
        out["flagged_by_group"] = {k: {g: int(flag[group == g].sum()) for g in GROUPS.values()} for k, (s, flag) in rivals.items()}
        out["by_group"] = [{"truth": "ai" if y[group == g][0] else "human"} | verdict_row(g, verdict[group == g]) for g in GROUPS.values()]
        out["by_generator"] = [verdict_row(g, verdict[(group != "GPT Image") & (group != "Midjourney 7") & (y == 1) & (note == g)]) for g in sorted(set(note[np.isin(group, ["Community AI images", "New AI models"])]))]
        unseen = (group == "Midjourney 7") | np.array([str(n).startswith(NEVER_TRAINED) for n in note])
        out["generators_never_trained_on"] = rate(verdict[unseen] == "likely_ai")
        art = (y == 0) & (group != "Photographs")
        out["human_art_wrongly_flagged"] = rate(verdict[art] == "likely_ai")
        out["summary"] = [
            verdict_row("Human art", verdict[art]), verdict_row("Human photographs", verdict[(y == 0) & ~art]),
            verdict_row("All AI images", verdict[y == 1]), verdict_row("AI models it never trained on", verdict[unseen]),
        ]
        with open(ROOT / "evaluation" / "per_image.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sha256", "truth", "group", "source", "verdict", "score", "spread"])
            for i in range(len(y)):
                w.writerow([sha[i], "ai" if y[i] else "human", group[i], note[i], verdict[i], round(float(score[i]), 4), round(float(spread[i]), 4)])
    d = np.load(DATA / "practice" / "partial-standard.npz")
    edited = logits(d["close"].astype(np.float32), d["wide"].astype(np.float32), head["weight"], float(head["bias"]))
    out["photos_partly_edited_with_ai"] = verdict_row("Real photos edited with AI", decide(sigmoid(t["slope"] * edited + t["shift"]), t)[0])
    out["notes"] = NOTES
    (ROOT / "evaluation" / "results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("metrics", "baselines", "same_false_alarms", "summary", "flagged_by_group", "by_group", "by_generator")}))
    print({k: (v["auc"], v["recall"], v["false_positive_rate"], v["verdicts"]["ai_wrongly_cleared"]["rate"]) for k, v in out["conditions"].items()})


if __name__ == "__main__":
    main()
