import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 4), round(min(1, c + h), 4)]


def auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):
        same = scores == v
        ranks[same] = ranks[same].mean()
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def tpr_at_fpr(labels, scores, fpr):
    labels, scores = np.asarray(labels), np.asarray(scores)
    human = np.sort(scores[labels == 0])[::-1]
    cut = human[int(np.floor(fpr * len(human)))]
    return float((scores[labels == 1] > cut).mean()), float(cut)
