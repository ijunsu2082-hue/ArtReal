import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import auc, tpr_at_fpr
from common import DATA, ROOT, load_rows

CONDITIONS = ["standard", "social", "screenshot"]
CLOSE = 2304
ORDER = ["original", "standard", "social", "screenshot", "cropped", "edited"]
FIRST_TEST = {"t-docci": "Photography", "t-digital": "Digital art", "t-sketch": "Traditional art", "t-watercolor": "Traditional art", "t-ink": "Traditional art"}
MAX_HUMAN_FLAGGED = 0.02
MAX_AI_CLEARED = 0.05


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def load(condition):
    rows, close, wide = [], [], []
    for split in ("dev", "test"):
        d = np.load(DATA / "practice" / f"{split}-{condition}.npz")
        by = {r["file"]: r for r in load_rows(split)}
        rows += [by[f] for f in d["files"]]
        close.append(d["close"].astype(np.float32))
        wide.append(d["wide"].astype(np.float32))
    for f in sorted((DATA / "fresh").glob("*.npz")):
        d = np.load(f)
        k = ORDER.index(condition)
        rows += [{"label": int(d["y"]), "source": f.stem, "group": FIRST_TEST.get(f.stem, "AI"), "sha256": s} for s in d["sha"]]
        close.append(d["close"][:, k].astype(np.float32))
        wide.append(d["wide"][:, k].astype(np.float32))
    return rows, np.concatenate(close), np.concatenate(wide)


def logits(close, wide, weight, bias):
    return close @ weight[:CLOSE] + (wide @ weight[CLOSE:] + bias)[:, None]


def decide(view_scores, t):
    score = view_scores.mean(1)
    spread = view_scores.max(1) - view_scores.min(1)
    out = np.where(score >= t["ai_at"], "likely_ai", np.where(score <= t["human_at"], "likely_human", "inconclusive"))
    out[spread > t["max_spread"]] = "inconclusive"
    return out, score, spread


def main():
    head = np.load(ROOT / "models" / "artreal-head.npz")
    y, z = [], []
    for c in CONDITIONS:
        rows, close, wide = load(c)
        y.append(np.array([r["label"] for r in rows]))
        z.append(logits(close, wide, head["weight"], float(head["bias"])))
        score = z[-1].mean(1)
        print(c, len(rows), "AUC", round(auc(y[-1], score), 4), "caught@2%", round(tpr_at_fpr(y[-1], score, 0.02)[0], 3))
    y, z = np.concatenate(y), np.concatenate(z)
    platt = LogisticRegression(alpha=1e-3, class_weight="balanced").fit(z.mean(1)[:, None], y)
    slope, shift = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    views = sigmoid(slope * z + shift)
    score = views.mean(1)
    human, ai = np.sort(score[y == 0]), np.sort(score[y == 1])
    ai_at = float(np.quantile(human, 1 - MAX_HUMAN_FLAGGED, method="higher")) + 1e-3
    human_at = float(np.quantile(ai, MAX_AI_CLEARED, method="lower")) - 1e-3
    t = {
        "ai_at": round(max(ai_at, 0.5), 3), "human_at": round(min(human_at, 0.5), 3), "max_spread": 0.6, "calibrated": True,
        "slope": round(slope, 5), "shift": round(shift, 5),
        "note": f"Set on {len(y) // len(CONDITIONS)} practice images so that at most {MAX_HUMAN_FLAGGED:.0%} of human images are flagged and at most {MAX_AI_CLEARED:.0%} of AI images are cleared. The final test images were not used.",
    }
    (ROOT / "config" / "thresholds.json").write_text(json.dumps(t, indent=2))
    verdict, _, _ = decide(views, t)
    for label, name in ((0, "human"), (1, "ai")):
        v = verdict[y == label]
        print(name, {k: round(float((v == k).mean()), 3) for k in ("likely_human", "inconclusive", "likely_ai")})
    print(t)


if __name__ == "__main__":
    main()
