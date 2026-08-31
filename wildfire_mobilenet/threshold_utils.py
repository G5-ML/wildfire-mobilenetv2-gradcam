import json
import logging
import os

import numpy as np
from sklearn.metrics import fbeta_score

from . import config

logger = logging.getLogger("wildfire.threshold")


def get_labels_and_probs(model, dataset):
    y_prob = model.predict(dataset, verbose=0).reshape(-1)
    y_true = np.concatenate([y.numpy() for _, y in dataset]).reshape(-1)
    return y_true, y_prob


def sweep_thresholds_for_f2(y_true: np.ndarray, y_prob: np.ndarray):
    scores = np.zeros(len(config.THRESHOLD_GRID))
    for i, t in enumerate(config.THRESHOLD_GRID):
        y_pred = (y_prob >= t).astype(int)
        scores[i] = fbeta_score(y_true, y_pred, beta=config.F_BETA, zero_division=0)

    best_idx = int(np.argmax(scores))
    return config.THRESHOLD_GRID[best_idx], float(scores[best_idx]), scores


def select_and_save_threshold(model, val_ds, out_dir: str) -> dict:
    logger.info("Running threshold sweep on validation set...")
    y_true, y_prob = get_labels_and_probs(model, val_ds)
    best_threshold, best_f2, _ = sweep_thresholds_for_f2(y_true, y_prob)

    payload = {
        "model_name": config.MODEL_NAME,
        "threshold": best_threshold,
        "val_f2": best_f2,
        "f_beta": config.F_BETA,
        "n_val_samples": int(len(y_true)),
    }
    os.makedirs(out_dir, exist_ok=True)
    threshold_path = os.path.join(out_dir, "threshold.json")
    with open(threshold_path, "w") as f:
        json.dump(payload, f, indent=2)

    logger.info("best_threshold=%.3f  best_val_F2=%.4f", best_threshold, best_f2)
    return payload


def load_threshold(threshold_json_path: str) -> float:
    with open(threshold_json_path) as f:
        return json.load(f)["threshold"]
