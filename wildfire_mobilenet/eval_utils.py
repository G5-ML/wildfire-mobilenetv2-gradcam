import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    roc_auc_score,
    roc_curve,
)

from . import config
from .threshold_utils import get_labels_and_probs

logger = logging.getLogger("wildfire.eval")


def _recall_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target_fpr: float) -> float:
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) > 0:
        return float(tpr[valid_idx[-1]])
    return float(np.interp(target_fpr, fpr, tpr))


def evaluate_test_set(model, test_ds, threshold: float, plots_dir: str) -> dict:
    os.makedirs(plots_dir, exist_ok=True)
    y_true, y_prob = get_labels_and_probs(model, test_ds)
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    f2 = fbeta_score(y_true, y_pred, beta=config.F_BETA, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    metrics = {
        "test_roc_auc": roc_auc,
        "test_pr_auc": pr_auc,
        "test_f2": f2,
        "test_brier_score": brier,
        "test_recall_at_fpr_1pct": _recall_at_fpr(fpr, tpr, 0.01),
        "test_recall_at_fpr_5pct": _recall_at_fpr(fpr, tpr, 0.05),
        "test_true_negatives": int(cm[0, 0]),
        "test_false_positives": int(cm[0, 1]),
        "test_false_negatives": int(cm[1, 0]),
        "test_true_positives": int(cm[1, 1]),
    }

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_yticks([0, 1]); ax.set_yticklabels(config.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{config.MODEL_NAME} - Confusion Matrix (thr={threshold:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{config.MODEL_NAME}_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.4f})", color="darkorange")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.axvline(0.01, linestyle=":", color="green", alpha=0.6, label="FPR=1%")
    ax.axvline(0.05, linestyle=":", color="red", alpha=0.6, label="FPR=5%")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{config.MODEL_NAME} - ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{config.MODEL_NAME}_roc_curve.png"), dpi=150)
    plt.close(fig)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(prob_pred, prob_true, marker="o", label=f"{config.MODEL_NAME} (Brier={brier:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Fraction of positives")
    ax.set_title(f"{config.MODEL_NAME} - Calibration Curve")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"{config.MODEL_NAME}_calibration_curve.png"), dpi=150)
    plt.close(fig)

    logger.info(
        "test ROC-AUC=%.4f PR-AUC=%.4f F2=%.4f Brier=%.4f Recall@FPR1%%=%.4f Recall@FPR5%%=%.4f",
        roc_auc, pr_auc, f2, brier, metrics["test_recall_at_fpr_1pct"], metrics["test_recall_at_fpr_5pct"],
    )

    metrics["confusion_matrix"] = cm.tolist()
    metrics["y_true"] = y_true
    metrics["y_prob"] = y_prob
    metrics["y_pred"] = y_pred
    return metrics
