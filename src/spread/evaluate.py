"""Scores comparing simulated and observed burned areas."""
from __future__ import annotations

import numpy as np


def binary_scores(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Cell-wise agreement between a predicted and an observed burned mask."""
    pred, obs = pred.astype(bool), obs.astype(bool)
    tp = np.sum(pred & obs)
    fp = np.sum(pred & ~obs)
    fn = np.sum(~pred & obs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "IoU": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,   # = Sorensen-Dice coefficient
        "precision": precision,
        "recall": recall,
        "pred_cells": int(pred.sum()),
        "obs_cells": int(obs.sum()),
    }


def roc_auc(prob: np.ndarray, obs: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney formulation, ties counted as 1/2)."""
    p, y = prob.ravel().astype(float), obs.ravel().astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sorted_p = p[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_p, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def brier_score(prob: np.ndarray, obs: np.ndarray) -> float:
    """Mean squared error of the burn probability (0 = perfect)."""
    return float(np.mean((prob.astype(float) - obs.astype(float)) ** 2))


def probabilistic_scores(prob: np.ndarray, obs: np.ndarray, domain: np.ndarray | None = None) -> dict:
    if domain is not None:
        prob, obs = prob[domain], obs[domain]
    return {"AUC": roc_auc(prob, obs), "Brier": brier_score(prob, obs),
            **{k: v for k, v in binary_scores(prob >= 0.5, obs).items() if k in ("IoU", "F1", "precision", "recall")}}
