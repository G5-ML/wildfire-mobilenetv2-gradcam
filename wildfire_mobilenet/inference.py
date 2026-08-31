import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from . import config
from .gradcam_utils import find_last_spatial_layer, make_gradcam_heatmap, overlay_heatmap_on_image

_CACHE = {}


def load_model_and_threshold(keras_path=config.KERAS_PATH, threshold_path=config.THRESHOLD_PATH):
    key = (str(keras_path), str(threshold_path))
    if key in _CACHE:
        return _CACHE[key]

    keras_path, threshold_path = Path(keras_path), Path(threshold_path)
    if not keras_path.is_file():
        raise FileNotFoundError(f"No saved model at {keras_path}. Run train.py first.")
    if not threshold_path.is_file():
        raise FileNotFoundError(f"No threshold.json at {threshold_path}. Run train.py first.")

    model = tf.keras.models.load_model(keras_path)
    with open(threshold_path) as f:
        threshold_payload = json.load(f)

    _CACHE[key] = (model, threshold_payload)
    return model, threshold_payload


def prepare_image(image) -> tuple[np.ndarray, np.ndarray]:
    """image: a file path, PIL.Image, or numpy array. Returns (raw_uint8, raw_float32)."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    img_resized = image.convert("RGB").resize(config.IMG_SIZE)
    raw = np.array(img_resized, dtype=np.uint8)
    return raw, raw.astype(np.float32)


def predict_and_explain(image, keras_path=config.KERAS_PATH, threshold_path=config.THRESHOLD_PATH) -> dict:
    model, threshold_payload = load_model_and_threshold(keras_path, threshold_path)
    threshold = threshold_payload["threshold"]

    raw_img, raw_float = prepare_image(image)
    preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    batch = preprocess_fn(raw_float[np.newaxis, ...])

    prob = float(model.predict(batch, verbose=0)[0, 0])
    label = "wildfire" if prob >= threshold else "nowildfire"

    last_conv_layer = find_last_spatial_layer(model)
    heatmap = make_gradcam_heatmap(batch, model, last_conv_layer)
    overlay = overlay_heatmap_on_image(raw_img, heatmap)

    return {
        "label": label,
        "confidence": prob,
        "threshold_used": threshold,
        "raw_image": raw_img,
        "gradcam_overlay": overlay,
    }
