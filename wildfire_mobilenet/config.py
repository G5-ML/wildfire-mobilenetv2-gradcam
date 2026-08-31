import os
from pathlib import Path

KAGGLE_DATASET_SLUG = "abdelghaniaaba/wildfire-prediction-dataset"

IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)
BATCH_SIZE = int(os.environ.get("WILDFIRE_BATCH_SIZE", "32"))
SEED = 42
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
CLASS_NAMES = ["nowildfire", "wildfire"]
POSITIVE_CLASS_INDEX = CLASS_NAMES.index("wildfire")

SPLIT_DIR_ALIASES = {
    "train": ["train"],
    "valid": ["valid", "val", "validation"],
    "test": ["test"],
}

MODEL_NAME = "MobileNetV2"
BACKBONE_KEY = "mobilenetv2"

STAGE1_EPOCHS = int(os.environ.get("WILDFIRE_STAGE1_EPOCHS", "15"))
STAGE2_EPOCHS = int(os.environ.get("WILDFIRE_STAGE2_EPOCHS", "15"))
STAGE1_LR = 1e-3
STAGE2_LR = 1e-5
FINE_TUNE_LAYERS = 55
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 2
REDUCE_LR_FACTOR = 0.5

F_BETA = 2.0
THRESHOLD_GRID = [round(t, 4) for t in [i / 1000 for i in range(0, 1001)]]

# Kaggle's /kaggle/working is writable; local execution continues to use the
# repository-relative default unless explicitly overridden.
_default_work_dir = "/kaggle/working/wildfire_work" if Path("/kaggle/working").is_dir() else "./wildfire_work"
WORK_DIR = os.environ.get("WILDFIRE_WORK_DIR", _default_work_dir)
MODELS_DIR = os.path.join(WORK_DIR, "models")
PLOTS_DIR = os.path.join(WORK_DIR, "plots")
REPORTS_DIR = os.path.join(WORK_DIR, "reports")

for _d in (WORK_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)

MODEL_DIR = os.path.join(MODELS_DIR, MODEL_NAME)
PLOT_DIR = os.path.join(PLOTS_DIR, MODEL_NAME)
KERAS_PATH = os.path.join(MODEL_DIR, f"{MODEL_NAME}.keras")
THRESHOLD_PATH = os.path.join(MODEL_DIR, "threshold.json")
