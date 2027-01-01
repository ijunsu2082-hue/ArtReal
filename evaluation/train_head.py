import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import CLOSE, CONDITIONS, load
from common import DATA, ROOT, load_rows

from metrics import auc, tpr_at_fpr

HUMAN_ART = ("Digital art", "Digital painting", "Illustration and print", "Traditional art")
CHOICES = [(0.01, 1), (0.01, 4), (0.001, 4), (0.01, 10)]
DIGITAL = ("h-opengameart", "h-digital-v1")
SHARED = "test-newest"


def gather():
    seen = {r["sha256"] for s in ("dev", "test") for r in load_rows(s)}
    seen |= {s for folder in ("fresh", "final") for f in (DATA / folder).glob("*.npz") for s in np.load(f)["sha"]}
    plan, total = [], 0
    for f in sorted((DATA / "big").glob("*.npz")):
        if ".part" in f.name:
            continue
        d = np.load(f)
        keep = []
        for i, s in enumerate(d["sha"]):
            if s not in seen:
                seen.add(s)
                keep.append(i)
        plan.append((f, keep, int(d["y"])))
        total += 2 * len(keep)
    x, y, w, k = np.empty((total, 6912), np.float32), np.empty(total, int), np.empty(total), 0
    digital = np.zeros(total, bool)
    for f, keep, label in plan:
        d = np.load(f)
        close, wide, n = d["close"], d["wide"], len(keep)
        for v in (0, 1):
            x[k : k + n, :CLOSE] = close[keep, v].astype(np.float32).mean(1)
            x[k : k + n, CLOSE:] = wide[keep, v]
            y[k : k + n], w[k : k + n] = label, 1 / np.sqrt(n)
            digital[k : k + n] = f.stem in DIGITAL
            k += n
    return x, y, w / w.mean(), digital, {f.stem: [label, len(keep)] for f, keep, label in plan}


def main():
    x, y, w, digital, sources = gather()
    print("images", len(y) // 2, "human", int((y == 0).sum() // 2), "AI", int((y == 1).sum() // 2), flush=True)
    mean, std = x.mean(0), x.std(0) + 1e-6
    x -= mean
    x /= std
    practice = []
    for c in CONDITIONS:
        rows, close, wide = load(c)
        ok = np.array([r["source"] != SHARED for r in rows])
        practice.append((c, np.array([r["label"] for r in rows])[ok], ((np.c_[close.mean(1), wide] - mean) / std)[ok], np.isin([r["group"] for r in rows], HUMAN_ART)[ok], np.array([r["group"].startswith("Digital") for r in rows])[ok]))
    results, best = {}, None
    for c, boost in CHOICES:
        m = LogisticRegression(alpha=1 / c, max_iter=150, class_weight="balanced").fit(x, y, sample_weight=np.where(digital, w * boost, w))
        row = {}
        for name, labels, p, art, dig in practice:
            s = m.decision_function(p)
            a, b = (labels == 1) | art, (labels == 1) | ~art
            row[name] = {"auc": auc(labels, s), **{f"caught_at_{z}": tpr_at_fpr(labels, s, z)[0] for z in (0.01, 0.02, 0.05)}, "art_auc": auc(labels[a], s[a]), "photo_auc": auc(labels[b], s[b]), "digital_flagged_at_0.02": (s[dig] > tpr_at_fpr(labels, s, 0.02)[1]).mean()}
            row[name] = {k: round(float(v), 4) for k, v in row[name].items()}
            print(c, boost, name, row[name], flush=True)
        results[f"C={c}, digital x{boost}"] = row
        value = np.mean([r["caught_at_0.02"] for r in row.values()])
        if best is None or value > best[0]:
            best = (value, [c, boost], m.coef_[0] / std, float(m.intercept_[0] - (m.coef_[0] * mean / std).sum()))
    np.savez(ROOT / "models" / "artreal-head.npz", weight=best[2], bias=best[3])
    (ROOT / "evaluation" / "training.json").write_text(json.dumps({"images": len(y) // 2, "chosen": best[1], "sources": sources, "practice": results}, indent=1))
    print("chosen", best[1])


if __name__ == "__main__":
    main()
