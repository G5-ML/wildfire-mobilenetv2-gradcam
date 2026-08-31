# Wildfire Detection - MobileNetV2 + Grad-CAM + Gradio

Binary wildfire/no-wildfire image classifier using a MobileNetV2 transfer-learning backbone, F2-optimal threshold selection, test diagnostics, and Grad-CAM explanations.

## Kaggle: recommended workflow

The repository is packaged as a normal Python project, so the Kaggle notebook does **not** need to clone the repository or modify `sys.path`.

You provide two separate things:

- **Code:** this GitHub repository.
- **Data:** the wildfire dataset attached to the Kaggle Notebook through **Add Input / Add Data**.

### Run in Kaggle

1. Create a Kaggle Notebook.
2. Attach the dataset `abdelghaniaaba/wildfire-prediction-dataset` through **Add Input / Add Data**.
3. Enable a GPU in Notebook Settings if available.
4. Import/open `Kaggle_Train.ipynb` or create a blank notebook with the same cells.
5. The first code cell installs this repository directly from GitHub:

```python
!pip install -q git+https://github.com/G5-ML/Wildfire-classification-TL-GradCam.git
```

6. The training cell then runs the installed console command:

```bash
wildfire-train
```

No manual repository cloning, `os.chdir()`, or `sys.path` edits are required.

The training code automatically searches `/kaggle/input` for the attached dataset containing `train`, `valid`/`validation`, and `test` splits with `wildfire` and `nowildfire` class directories.

Artifacts are written to:

```text
/kaggle/working/wildfire_work/
├── models/MobileNetV2/
│   ├── MobileNetV2.keras
│   └── threshold.json
├── plots/MobileNetV2/
└── reports/
```

## Kaggle data layout

The attached dataset may appear at different mounted paths. The project discovers it automatically rather than hard-coding one path.

Expected logical structure:

```text
<dataset-root>/
├── train/
│   ├── nowildfire/
│   └── wildfire/
├── valid/
│   ├── nowildfire/
│   └── wildfire/
└── test/
    ├── nowildfire/
    └── wildfire/
```

## Local execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Train:

```bash
python train.py
```

Or, after installing the project itself:

```bash
pip install .
wildfire-train
```

Outside Kaggle, `train.py` falls back to downloading the configured Kaggle dataset with `kagglehub` when no explicit dataset directory is supplied.

You can also provide an existing dataset root:

```bash
python train.py --dataset-dir /path/to/wildfire-prediction-dataset
```

To allow deletion of invalid files on a writable local dataset:

```bash
python train.py --dataset-dir /path/to/wildfire-prediction-dataset --delete-corrupted
```

Launch the local Gradio app:

```bash
python app.py
```

## Project structure

```text
.
├── pyproject.toml
├── requirements.txt
├── train.py
├── app.py
├── Kaggle_Train.ipynb
└── wildfire_mobilenet/
    ├── __init__.py
    ├── config.py
    ├── data_utils.py
    ├── model_utils.py
    ├── train_utils.py
    ├── threshold_utils.py
    ├── eval_utils.py
    ├── gradcam_utils.py
    └── inference.py
```

## Pipeline

The training pipeline is unchanged in substance:

1. Locate the dataset and `train` / `valid` / `test` splits.
2. Validate images.
3. Train MobileNetV2 with an ImageNet backbone in two stages: frozen backbone -> partial fine-tuning.
4. Select the decision threshold that maximizes validation F2.
5. Evaluate the held-out test set with ROC-AUC, PR-AUC, F2, Brier score, recall at low FPR, and a confusion matrix.
6. Generate Grad-CAM examples.
7. Save the Keras model and threshold JSON.

## Why F2

F2 weights recall more heavily than precision. For wildfire detection, that makes threshold selection more aligned with avoiding missed fires than F1.

## Package / Kaggle design

`pyproject.toml` installs both:

- the `wildfire_mobilenet` Python package, and
- the `wildfire-train` command that invokes `train.main()`.

This keeps the Kaggle notebook small while preserving normal GitHub/local Python-package usage.
