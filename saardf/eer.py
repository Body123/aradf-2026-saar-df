"""Equal Error Rate, the ArA-DF 2026 metric.

Convention: higher score = more likely bona fide; label 1 = bona fide, 0 = spoof.
EER depends only on how the scores rank, so their scale doesn't matter. Lower is better.
"""
import numpy as np


def _det(target_scores, nontarget_scores):
    target_scores = np.asarray(target_scores, dtype=float)
    nontarget_scores = np.asarray(nontarget_scores, dtype=float)
    n_t, n_n = target_scores.size, nontarget_scores.size
    if n_t == 0 or n_n == 0:
        raise ValueError(f"need both classes (bona fide={n_t}, spoof={n_n})")
    scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(n_t), np.zeros(n_n)))
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    tar_sums = np.cumsum(labels)
    nontar_sums = n_n - (np.arange(1, scores.size + 1) - tar_sums)
    frr = np.concatenate(([0.0], tar_sums / n_t))
    far = np.concatenate(([1.0], nontar_sums / n_n))
    thr = np.concatenate(([scores[order[0]] - 1e-6], scores[order]))
    return frr, far, thr


def compute_eer(scores, labels):
    """Return ``(eer, threshold)``; eer is a fraction (0.0242 = 2.42 %)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    frr, far, thr = _det(scores[labels == 1], scores[labels == 0])
    i = np.nanargmin(np.abs(frr - far))
    return float((frr[i] + far[i]) / 2.0), float(thr[i])
