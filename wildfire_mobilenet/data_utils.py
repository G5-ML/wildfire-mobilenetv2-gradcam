import glob
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from . import config

logger = logging.getLogger("wildfire.data")
AUTOTUNE = tf.data.AUTOTUNE


def is_kaggle() -> bool:
    return Path("/kaggle/input").is_dir()




def find_attached_dataset_root(input_root: str = "/kaggle/input") -> str:
    """Find a dataset root mounted by Kaggle in a single filesystem walk.

    Kaggle may expose a dataset as /kaggle/input/<dataset> or through an
    additional nesting level such as /kaggle/input/datasets/<owner>/<dataset>.
    """
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Kaggle input directory does not exist: {root}")

    aliases_by_name = {
        alias: split
        for split, aliases in config.SPLIT_DIR_ALIASES.items()
        for alias in aliases
    }
    candidates: dict[Path, dict[str, Path]] = defaultdict(dict)

    for dirpath, dirnames, _ in os.walk(root):
        base = os.path.basename(dirpath).lower()
        split = aliases_by_name.get(base)
        if split is None:
            continue

        subdirs = {d.lower() for d in dirnames}
        if {"wildfire", "nowildfire"}.issubset(subdirs):
            candidates[Path(dirpath).resolve().parent][split] = Path(dirpath).resolve()

    complete = [
        (dataset_root, splits)
        for dataset_root, splits in candidates.items()
        if set(splits) == set(config.SPLIT_DIR_ALIASES)
    ]
    if not complete:
        raise FileNotFoundError(
            "No attached Kaggle dataset with train/valid/test splits was found "
            f"under {root}. Expected class directories: {config.CLASS_NAMES}."
        )

    complete.sort(key=lambda item: str(item[0]))
    if len(complete) > 1:
        joined = "\n".join(f"  - {root}" for root, _ in complete)
        raise RuntimeError(
            "Multiple Kaggle dataset roots match the expected layout. "
            "Pass --dataset-dir explicitly:\n" + joined
        )

    dataset_root = complete[0][0]
    logger.info("Using attached Kaggle dataset: %s", dataset_root)
    return str(dataset_root)


def resolve_dataset_root(dataset_dir: str | None = None) -> str:
    """Resolve the dataset source for local, Kaggle, or Colab execution."""
    if dataset_dir:
        root = Path(dataset_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {root}")
        return str(root)

    if is_kaggle():
        return find_attached_dataset_root()

    return download_dataset()


def download_dataset() -> str:
    import kagglehub

    path = kagglehub.dataset_download(config.KAGGLE_DATASET_SLUG)
    logger.info("Dataset downloaded to: %s", path)
    return path


def locate_split_dirs(dataset_root: str) -> dict:
    found = {}
    for split, aliases in config.SPLIT_DIR_ALIASES.items():
        for dirpath, dirnames, _ in os.walk(dataset_root):
            base = os.path.basename(dirpath).lower()
            if base in aliases:
                subdirs = {d.lower() for d in dirnames}
                if {"wildfire", "nowildfire"}.issubset(subdirs):
                    found[split] = dirpath
                    break

    missing = set(config.SPLIT_DIR_ALIASES) - set(found)
    if missing:
        raise FileNotFoundError(
            f"Could not locate split directories for: {sorted(missing)} under {dataset_root}"
        )

    # Prevent accidentally mixing splits from different dataset branches when
    # several similarly-named layouts exist below the same root.
    parents = {Path(path).resolve().parent for path in found.values()}
    if len(parents) != 1:
        raise RuntimeError(
            f"Found split directories under different parents: {sorted(map(str, parents))}. "
            "Pass a narrower --dataset-dir."
        )

    logger.info("Located splits: %s", found)
    return found


def _is_image_valid(path: str) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        return False

    try:
        arr = cv2.imread(path)
        if arr is None or arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return False
    except Exception:
        return False

    try:
        raw = tf.io.read_file(path)
        decoded = tf.io.decode_image(raw, channels=3, expand_animations=False)
        if decoded.shape[0] is None or decoded.shape[0] == 0 or decoded.shape[1] == 0:
            return False
    except Exception:
        return False

    return True


def scan_and_clean_corrupted_images(split_dirs: dict, delete_corrupted: bool | None = None) -> dict:
    """Validate images without mutating read-only Kaggle input by default."""
    if delete_corrupted is None:
        delete_corrupted = not is_kaggle()

    summary = {
        "total_scanned": 0,
        "total_deleted": 0,
        "total_invalid": 0,
        "deleted_paths": [],
        "invalid_paths": [],
        "by_split_class": defaultdict(lambda: {"scanned": 0, "invalid": 0, "deleted": 0}),
        "delete_requested": bool(delete_corrupted),
    }

    for split, split_path in split_dirs.items():
        for class_name in config.CLASS_NAMES:
            class_dir = os.path.join(split_path, class_name)
            if not os.path.isdir(class_dir):
                candidates = [d for d in os.listdir(split_path) if d.lower() == class_name.lower()]
                if not candidates:
                    logger.warning("Missing class dir: %s", class_dir)
                    continue
                class_dir = os.path.join(split_path, candidates[0])

            files = []
            for ext in config.VALID_EXTENSIONS:
                files.extend(glob.glob(os.path.join(class_dir, f"*{ext}")))
                files.extend(glob.glob(os.path.join(class_dir, f"*{ext.upper()}")))

            key = f"{split}/{class_name}"
            for fpath in files:
                summary["total_scanned"] += 1
                summary["by_split_class"][key]["scanned"] += 1

                if not _is_image_valid(fpath):
                    summary["total_invalid"] += 1
                    summary["by_split_class"][key]["invalid"] += 1
                    summary["invalid_paths"].append(fpath)

                    if delete_corrupted and os.access(fpath, os.W_OK):
                        try:
                            os.remove(fpath)
                            summary["total_deleted"] += 1
                            summary["by_split_class"][key]["deleted"] += 1
                            summary["deleted_paths"].append(fpath)
                        except OSError as e:
                            logger.error("Failed to delete %s: %s", fpath, e)
                    else:
                        logger.warning("Invalid image left untouched (read-only or deletion disabled): %s", fpath)

    print(
        f"Scanned {summary['total_scanned']} images, "
        f"found {summary['total_invalid']} invalid, "
        f"deleted {summary['total_deleted']}."
    )
    for key, counts in sorted(summary["by_split_class"].items()):
        print(
            f"  {key:<25} scanned={counts['scanned']:<6} "
            f"invalid={counts['invalid']:<6} deleted={counts['deleted']}"
        )

    return summary


def save_scan_summary(summary: dict, out_path: str) -> str:
    serializable = {**summary, "by_split_class": dict(summary["by_split_class"])}
    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    return out_path


def get_preprocess_fn():
    return tf.keras.applications.mobilenet_v2.preprocess_input


def _build_augmentation_layer() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=config.SEED),
            tf.keras.layers.RandomRotation(0.08, seed=config.SEED),
            tf.keras.layers.RandomBrightness(
                factor=0.15, value_range=(0.0, 255.0), seed=config.SEED
            ),
        ],
        name="augmentation",
    )


def _raw_dataset(directory: str, shuffle: bool) -> tf.data.Dataset:
    ds = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=config.CLASS_NAMES,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        image_size=config.IMG_SIZE,
        shuffle=shuffle,
        seed=config.SEED,
    )
    if hasattr(ds, "ignore_errors"):
        ds = ds.ignore_errors()
    else:
        ds = ds.apply(tf.data.experimental.ignore_errors())
    return ds


def build_datasets(split_dirs: dict):
    preprocess_input = get_preprocess_fn()
    augment = _build_augmentation_layer()

    train_raw = _raw_dataset(split_dirs["train"], shuffle=True)
    val_raw = _raw_dataset(split_dirs["valid"], shuffle=False)
    test_raw = _raw_dataset(split_dirs["test"], shuffle=False)

    def prep(ds, training: bool) -> tf.data.Dataset:
        if training:
            ds = ds.map(
                lambda x, y: (augment(x, training=True), y),
                num_parallel_calls=AUTOTUNE,
            )
        ds = ds.map(
            lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
            num_parallel_calls=AUTOTUNE,
        )
        # Do not hold the complete validation/test tensors in RAM. This is
        # especially important on Kaggle, where attached datasets are often
        # considerably larger than a local development copy.
        return ds.prefetch(AUTOTUNE)

    train_ds = prep(train_raw, training=True)
    val_ds = prep(val_raw, training=False)
    test_ds = prep(test_raw, training=False)
    return train_ds, val_ds, test_ds


def build_raw_test_dataset(split_dirs: dict) -> tf.data.Dataset:
    raw = _raw_dataset(split_dirs["test"], shuffle=False)
    return raw.map(
        lambda x, y: (tf.cast(x, tf.float32), y),
        num_parallel_calls=AUTOTUNE,
    )


def dataset_class_counts(split_dirs: dict) -> dict:
    counts = {}
    valid_exts = {ext.lower() for ext in config.VALID_EXTENSIONS}

    for split, path in split_dirs.items():
        counts[split] = {}
        for class_name in config.CLASS_NAMES:
            class_dir = None
            for entry in Path(path).iterdir():
                if entry.is_dir() and entry.name.lower() == class_name.lower():
                    class_dir = entry
                    break

            if class_dir is None:
                continue

            counts[split][class_name] = sum(
                1 for file_path in class_dir.iterdir()
                if file_path.is_file() and file_path.suffix.lower() in valid_exts
            )
    return counts
