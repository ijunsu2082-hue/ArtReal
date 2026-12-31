import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import auc, tpr_at_fpr
from common import DATA, ROOT, load_rows

CONDITIONS = ["standard", "social"]
MAX_HUMAN_FLAGGED = 0.02
MAX_AI_CLEARED = 0.05


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def load(split, condition):
    d = np.load(DATA / "embeddings" / f"{split}-{condition}.npz")
    rows = {r["file"]: r for r in load_rows(split)}
    keep = [i for i, f in enumerate(d["files"]) if f in rows]
    return [rows[d["files"][i]] for i in keep], d["feats"][keep], d["logits"][keep]


def head():
    h = np.load(ROOT / "models" / "artreal-head.npz")
    info = json.loads((ROOT / "evaluation" / "training.json").read_text())
    block = {"frontier": slice(0, 384), "commfor": slice(384, 768), "both": slice(0, 768)}[info["features"]]
    return h["weight"], float(h["bias"]), block


def decide(view_scores, t):
    score = view_scores.mean(1)
    spread = view_scores.max(1) - view_scores.min(1)
    out = np.where(score >= t["ai_at"], "likely_ai", np.where(score <= t["human_at"], "likely_human", "inconclusive"))
    out[spread > t["max_spread"]] = "inconclusive"
    return out, score, spread


def main():
    w, b, block = head()
    y, z, base = [], [], []
    for c in CONDITIONS:
        rows, feats, logits = load("dev", c)
        y.append(np.array([r["label"] for r in rows]))
        z.append(feats[:, :, block] @ w + b)
        base.append(logits)
    for c, yy, zz, bb in zip(CONDITIONS, y, z, base):
        print(c, len(yy), "ArtReal AUC", round(auc(yy, zz.mean(1)), 4), "caught@2%", round(tpr_at_fpr(yy, zz.mean(1), 0.02)[0], 3),
              "| Frontier AUC", round(auc(yy, bb[:, :, 0].mean(1)), 4), "caught@2%", round(tpr_at_fpr(yy, bb[:, :, 0].mean(1), 0.02)[0], 3))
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
        "note": f"Set on {len(y) // len(CONDITIONS)} tuning images so that at most {MAX_HUMAN_FLAGGED:.0%} of human images are flagged and at most {MAX_AI_CLEARED:.0%} of AI images are cleared. The final test images were not used.",
    }
    (ROOT / "config" / "thresholds.json").write_text(json.dumps(t, indent=2))
    verdict, _, _ = decide(views, t)
    for label, name in ((0, "human"), (1, "ai")):
        v = verdict[y == label]
        print(name, {k: round(float((v == k).mean()), 3) for k in ("likely_human", "inconclusive", "likely_ai")})
    print(t)


if __name__ == "__main__":
    main()
