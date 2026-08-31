import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

logger = logging.getLogger("wildfire.gradcam")


def find_last_spatial_layer(model: tf.keras.Model) -> str:
    """Last layer with a rank-4 (batch,H,W,C) output - the conv layer before pooling."""
    for layer in reversed(model.layers):
        shape = getattr(layer, "output_shape", None)
        if shape is None:
            try:
                shape = layer.output.shape
            except Exception:
                continue
        if isinstance(shape, list):
            shape = shape[0]
        if shape is not None and len(shape) == 4:
            return layer.name
    raise ValueError("No 4D-output layer found - Grad-CAM needs a conv layer before pooling.")


def make_gradcam_heatmap(img_batch: np.ndarray, model: tf.keras.Model, last_conv_layer_name: str) -> np.ndarray:
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_batch, training=False)
        # Differentiate w.r.t. conv_output in its original dtype - casting it
        # to float32 first can disconnect it from the tape on some TF versions.
        predictions = tf.cast(predictions, tf.float32)
        loss = predictions[:, 0]

    grads = tf.cast(tape.gradient(loss, conv_output), tf.float32)
    conv_output = tf.cast(conv_output, tf.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap_on_image(raw_image_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    import cv2

    h, w = raw_image_uint8.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return np.uint8(heatmap_color * alpha + raw_image_uint8 * (1 - alpha))


def generate_gradcam_grid(
    model, raw_images, preprocessed_images, y_true, y_prob, y_pred,
    out_dir: str, n_examples: int = 8,
):
    last_conv_layer_name = find_last_spatial_layer(model)

    correct_idx = np.where(y_true == y_pred)[0]
    incorrect_idx = np.where(y_true != y_pred)[0]
    n_incorrect = min(n_examples // 2, len(incorrect_idx))
    n_correct = min(n_examples - n_incorrect, len(correct_idx))
    if n_incorrect + n_correct < n_examples:
        n_correct = min(len(correct_idx), n_examples - n_incorrect)

    rng = np.random.default_rng(42)
    chosen_correct = rng.choice(correct_idx, size=n_correct, replace=False) if n_correct else np.array([], dtype=int)
    chosen_incorrect = rng.choice(incorrect_idx, size=n_incorrect, replace=False) if n_incorrect else np.array([], dtype=int)
    chosen = np.concatenate([chosen_correct, chosen_incorrect])

    n_cols = 4
    n_rows = int(np.ceil(len(chosen) / n_cols)) if len(chosen) else 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4.2 * n_rows))
    axes = np.array(axes).reshape(-1)

    class_names = ["nowildfire", "wildfire"]
    for ax_i, idx in enumerate(chosen):
        heatmap = make_gradcam_heatmap(preprocessed_images[idx : idx + 1], model, last_conv_layer_name)
        raw_img = raw_images[idx].astype(np.uint8)
        overlay = overlay_heatmap_on_image(raw_img, heatmap)

        is_correct = y_true[idx] == y_pred[idx]
        title = (
            f"true={class_names[int(y_true[idx])]} pred={class_names[int(y_pred[idx])]} "
            f"({y_prob[idx]:.2f})\n{'CORRECT' if is_correct else 'WRONG'}"
        )
        axes[ax_i].imshow(overlay)
        axes[ax_i].set_title(title, fontsize=9, color=("green" if is_correct else "red"))
        axes[ax_i].axis("off")

    for ax in axes[len(chosen):]:
        ax.axis("off")

    fig.suptitle(f"MobileNetV2 - Grad-CAM (layer: '{last_conv_layer_name}')", fontsize=12)
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "MobileNetV2_gradcam_grid.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    logger.info("Grad-CAM grid saved to %s (layer=%s)", out_path, last_conv_layer_name)
    return out_path, last_conv_layer_name


def collect_gradcam_inputs(test_ds, raw_test_ds, max_batches: int = 6):
    raw_list, prep_list = [], []
    for (raw_x, _), (prep_x, _) in zip(raw_test_ds.take(max_batches), test_ds.take(max_batches)):
        raw_list.append(raw_x.numpy())
        prep_list.append(prep_x.numpy())
    return np.concatenate(raw_list, axis=0), np.concatenate(prep_list, axis=0)
