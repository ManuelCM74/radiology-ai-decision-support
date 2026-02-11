from __future__ import annotations

from typing import Dict, Tuple, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve, f1_score


def sensitivity_at_specificity(
    labels: np.ndarray,
    probs: np.ndarray,
    target_specificity: float = 0.90,
) -> Tuple[float, Optional[Dict[str, float]]]:
    fpr, tpr, thr = roc_curve(labels, probs)
    specificity = 1.0 - fpr

    mask = specificity >= target_specificity
    if not np.any(mask):
        return float("nan"), None

    best_idx = np.argmax(tpr[mask])
    sel_tpr = tpr[mask][best_idx]
    sel_thr = thr[mask][best_idx]
    sel_spec = specificity[mask][best_idx]

    return float(sel_tpr), {"threshold": float(sel_thr), "specificity": float(sel_spec)}


def evaluate_binary_classifier(
    labels: np.ndarray,
    logits: np.ndarray,
    target_specificity: float = 0.90,
) -> Dict[str, float | dict | None]:
    probs = torch.sigmoid(torch.tensor(logits)).numpy()

    auc = roc_auc_score(labels, probs)
    f1 = f1_score(labels, (probs >= 0.5).astype(int))

    sens, op = sensitivity_at_specificity(labels, probs, target_specificity)

    return {
        "auc": float(auc),
        "f1@0.5": float(f1),
        f"sens@spec{target_specificity:.2f}": float(sens),
        "operating_point": op,
    }
