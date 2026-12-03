from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[int],
    y_probability: Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float | int | list[list[int]] | None]:
    truth = np.asarray(y_true, dtype=int)
    probability = np.asarray(y_probability, dtype=float)
    prediction = (probability >= threshold).astype(int)

    try:
        roc_auc: float | None = float(roc_auc_score(truth, probability))
    except ValueError:
        roc_auc = None

    matrix = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "roc_auc": roc_auc,
        "confusion_matrix": matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }
