"""Binary classification metrics for EEG seizure detection."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_binary_metrics(
    y_true,
    y_prob,
    threshold: float = 0.5,
) -> dict:
    """Calculate binary classification metrics from labels and probabilities."""

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_true.ndim != 1 or y_prob.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional.")

    if y_true.size == 0 or y_true.size != y_prob.size:
        raise ValueError("Inputs must be non-empty and have equal lengths.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1.")

    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob must contain only finite values.")

    if ((y_prob < 0) | (y_prob > 1)).any():
        raise ValueError("y_prob must be between 0 and 1.")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")

    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else 0.0
    )

    auroc = (
        float(roc_auc_score(y_true, y_prob))
        if np.unique(y_true).size == 2
        else float("nan")
    )

    auprc = (
        float(average_precision_score(y_true, y_prob))
        if np.any(y_true == 1)
        else float("nan")
    )

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
