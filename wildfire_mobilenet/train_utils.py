import logging
import os

import tensorflow as tf

from . import config, model_utils

logger = logging.getLogger("wildfire.train")


def _partition_backbone_and_head(model, backbone):
    backbone_ids = {id(layer) for layer in backbone.layers}
    backbone_layers = [layer for layer in model.layers if id(layer) in backbone_ids]
    head_layers = [layer for layer in model.layers if id(layer) not in backbone_ids]
    return backbone_layers, head_layers


def set_fine_tune_trainable(model, backbone, n_unfreeze: int):
    backbone_layers, head_layers = _partition_backbone_and_head(model, backbone)

    for layer in backbone_layers:
        layer.trainable = False

    unfreeze_zone = backbone_layers[-n_unfreeze:] if n_unfreeze > 0 else []
    for layer in unfreeze_zone:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    for layer in head_layers:
        layer.trainable = True

    logger.info("Unfroze %d/%d trailing backbone layers", len(unfreeze_zone), len(backbone_layers))


def _callbacks(stage_name: str):
    checkpoint_dir = os.path.join(config.MODEL_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{stage_name}_best.keras")

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-8, verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path, monitor="val_auc", mode="max",
            save_best_only=True, verbose=1,
        ),
    ]


def train_two_stage(train_ds, val_ds):
    model, backbone, n_backbone_layers = model_utils.build_model()

    logger.info("Stage 1: training head only, lr=%s", config.STAGE1_LR)
    backbone_layers, head_layers = _partition_backbone_and_head(model, backbone)
    for layer in backbone_layers:
        layer.trainable = False
    for layer in head_layers:
        layer.trainable = True
    model_utils.compile_model(model, config.STAGE1_LR)

    history_stage1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=config.STAGE1_EPOCHS,
        callbacks=_callbacks("stage1_frozen"),
        verbose=2,
    )

    logger.info("Stage 2: fine-tuning top %d backbone layers, lr=%s",
                config.FINE_TUNE_LAYERS, config.STAGE2_LR)
    set_fine_tune_trainable(model, backbone, config.FINE_TUNE_LAYERS)
    model_utils.compile_model(model, config.STAGE2_LR)

    history_stage2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=config.STAGE2_EPOCHS,
        callbacks=_callbacks("stage2_finetune"),
        verbose=2,
    )

    return model, backbone, n_backbone_layers, history_stage1, history_stage2
