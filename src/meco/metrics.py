"""Compute the primary test metric for each MECO task."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score

from .data import TASKS


def emotion(subjects, y, pred, task):
    """Score participants separately so the number of windows does not affect their weight."""
    use_acc = TASKS[task] in ("valence", "arousal")
    rows = {}
    for subject in np.unique(subjects):
        keep = subjects == subject
        truth, prediction = y[keep], pred[keep]
        if use_acc:
            score = {"acc": float(np.mean(prediction == truth))}
        else:
            uar = recall_score(
                truth, prediction, labels=np.unique(truth), average="macro", zero_division=0
            )
            score = {"uar": float(uar)}
        rows[str(subject)] = dict(windows=len(truth), **score)
    return rows


def cognitive(mmse, probability, estimate):
    """Report UAR for cognitive status and MAE in MMSE points for score regression."""
    truth = mmse.astype(float)
    result = {}
    if probability is not None:
        result["uar"] = float(balanced_accuracy_score(truth <= 26, probability >= 0.5))
    if estimate is not None:
        result["mae"] = float(np.abs(truth - estimate).mean())
    return result
