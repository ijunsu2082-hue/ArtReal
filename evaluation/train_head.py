import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import auc, tpr_at_fpr
from common import DATA, ROOT

CHOSEN = 0.003
DIGITAL_WEIGHT = 3.0
BLOCKS = {"frontier": slice(0, 384), "commfor": slice(384, 768), "both": slice(0, 768)}
PENALTIES = [0.0003, 0.001, 0.003, 0.01, 0.03]
PAIRS = [
    ("h-cleveland", "a-gpt"), ("h-commons-a", "a-pref"), ("h-nypl", "a-seedream"),
    ("h-nga", "a-nbpro"), ("h-commons-b", "a-qwen"), ("h-loc", "a-qwen"), ("h-digital", "a-pref"),
]


def load():
    x, y, source = [], [], []
    for path in sorted((DATA / "features").glob("[ah]-*.npz")):
        d = np.load(path)
        if len(d["x"]):
            x.append(d["x"])
            y += [int(d["y"])] * len(d["x"])
            source += [path.stem] * len(d["x"])
    return np.concatenate(x), np.array(y), np.array(source)


def fit(x, y, source, c):
    views = x.shape[1]
    weight = np.where(source == "h-digital", DIGITAL_WEIGHT, 1.0)
    model = LogisticRegression(alpha=1 / c, max_iter=500, class_weight="balanced")
    model.fit(x.reshape(-1, x.shape[-1]), np.repeat(y, views), sample_weight=np.repeat(weight, views))
    return model.coef_[0], float(model.intercept_[0])


def main():
    x, y, source = load()
    x = x[:, :, BLOCKS["frontier"]]
    report = []
    for c in PENALTIES:
        folds = []
        for pair in PAIRS:
            held = np.array([s.startswith(pair) for s in source])
            if len(set(y[held])) < 2:
                continue
            w, b = fit(x[~held], y[~held], source[~held], c)
            s = x[held][:, 0] @ w + b
            folds.append((auc(y[held], s), tpr_at_fpr(y[held], s, 0.02)[0]))
        mean = np.mean(folds, axis=0)
        report.append({"C": c, "auc": round(float(mean[0]), 4), "caught_at_2pct_false_alarms": round(float(mean[1]), 4)})
        print(report[-1])
    w, b = fit(x, y, source, CHOSEN)
    np.savez(ROOT / "models" / "artreal-head.npz", weight=w.astype(np.float32), bias=np.float32(b))
    info = {
        "features": "frontier", "C": CHOSEN, "held_out_source_results": report,
        "human_images": int((y == 0).sum()), "ai_images": int((y == 1).sum()),
        "sources": {str(s): int((source == s).sum()) for s in np.unique(source)},
    }
    (ROOT / "evaluation" / "training.json").write_text(json.dumps(info, indent=2))
    print("trained on", info["human_images"], "human and", info["ai_images"], "AI images")


if __name__ == "__main__":
    main()
