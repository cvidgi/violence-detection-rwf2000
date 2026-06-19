import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_score):
    """Binary metrics. Positive class = Fight (label 1). `y_score` is P(Fight)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def threshold_metrics(y_true, y_score, tau, *, include_auc=False):
    """Confusion-counts и стандартные метрики при пороге tau.

    Поля результата:
      tp, fp, tn, fn - целые;
      precision, recall, fpr, tpr, f1, accuracy - float (NaN, если знаменатель 0);
      roc_auc - float, добавляется при include_auc=True (NaN, если в выборке нет
      одновременно положительных и отрицательных).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    P = int((y_true == 1).sum())
    N = int((y_true == 0).sum())
    yhat = (y_score >= tau).astype(np.int64)
    tp = int(((yhat == 1) & (y_true == 1)).sum())
    fp = int(((yhat == 1) & (y_true == 0)).sum())
    fn = int(((yhat == 0) & (y_true == 1)).sum())
    tn = int(((yhat == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / P if P > 0 else float("nan")
    fpr = fp / N if N > 0 else float("nan")
    tpr = recall
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 and not np.isnan(recall)
        else 0.0
    )
    accuracy = (tp + tn) / max(1, P + N)

    out = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "tpr": tpr,
        "f1": f1,
        "accuracy": accuracy,
    }
    if include_auc:
        out["roc_auc"] = (
            float(roc_auc_score(y_true, y_score)) if P > 0 and N > 0 else float("nan")
        )
    return out
