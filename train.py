import argparse
import logging
import os

import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("wildfire.train_script")


def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV2 wildfire classifier")
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help=(
            "Dataset root. On Kaggle this can be omitted: the script automatically "
            "discovers an attached dataset under /kaggle/input."
        ),
    )
    parser.add_argument(
        "--delete-corrupted",
        action="store_true",
        help="Delete invalid images when the source directory is writable. "
             "Disabled by default to keep Kaggle /kaggle/input untouched.",
    )
    parser.add_argument("--gradcam-examples", type=int, default=8)
    args = parser.parse_args()

    if tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        logger.info("GPU detected - using mixed_float16 policy")
    else:
        logger.info("No GPU detected - training will run on CPU")

    from wildfire_mobilenet import config, data_utils, eval_utils, gradcam_utils, threshold_utils, train_utils

    dataset_root = data_utils.resolve_dataset_root(args.dataset_dir)
    split_dirs = data_utils.locate_split_dirs(dataset_root)

    scan_summary = data_utils.scan_and_clean_corrupted_images(
        split_dirs,
        delete_corrupted=args.delete_corrupted,
    )
    if scan_summary["total_invalid"] and not scan_summary["total_deleted"]:
        logger.warning(
            "%d invalid images were found but not removed. "
            "tf.data.ignore_errors() will skip unreadable files during training.",
            scan_summary["total_invalid"],
        )

    class_counts = data_utils.dataset_class_counts(split_dirs)
    logger.info("Dataset root: %s", dataset_root)
    logger.info("Class counts: %s", class_counts)

    train_ds, val_ds, test_ds = data_utils.build_datasets(split_dirs)
    raw_test_ds = data_utils.build_raw_test_dataset(split_dirs)

    model, backbone, n_backbone_layers, _, _ = train_utils.train_two_stage(train_ds, val_ds)

    threshold_payload = threshold_utils.select_and_save_threshold(
        model, val_ds, out_dir=config.MODEL_DIR
    )
    best_threshold = threshold_payload["threshold"]

    test_metrics = eval_utils.evaluate_test_set(
        model, test_ds, best_threshold, plots_dir=config.PLOT_DIR
    )

    raw_imgs, prep_imgs = gradcam_utils.collect_gradcam_inputs(
        test_ds, raw_test_ds, max_batches=6
    )
    n_available = min(len(raw_imgs), len(test_metrics["y_true"]))
    gradcam_utils.generate_gradcam_grid(
        model,
        raw_imgs[:n_available],
        prep_imgs[:n_available],
        test_metrics["y_true"][:n_available],
        test_metrics["y_prob"][:n_available],
        test_metrics["y_pred"][:n_available],
        out_dir=config.PLOT_DIR,
        n_examples=args.gradcam_examples,
    )

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save(config.KERAS_PATH)

    print("=" * 70)
    print(f"Dataset: {dataset_root}")
    print(f"Model saved to: {config.KERAS_PATH}")
    print(f"Threshold saved to: {config.THRESHOLD_PATH}")
    print(f"Plots saved under: {config.PLOT_DIR}")
    print(
        f"Threshold: {best_threshold:.3f}  "
        f"Test F2: {test_metrics['test_f2']:.4f}  "
        f"Test ROC-AUC: {test_metrics['test_roc_auc']:.4f}"
    )
    print("Run `python app.py` for local/hosted Gradio inference.")
    print("=" * 70)


if __name__ == "__main__":
    main()
