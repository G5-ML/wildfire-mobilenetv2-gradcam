import tensorflow as tf
from tensorflow.keras import layers, models

from . import config


def _add_shared_head(x: tf.Tensor) -> tf.Tensor:
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense_128")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    return layers.Dense(1, activation="sigmoid", dtype="float32", name="head_predictions")(x)


def build_model():
    # Built on backbone.output (not backbone(inputs)) so backbone layers stay
    # flat in model.layers - required for gradcam_utils' auto layer detection.
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=config.IMG_SHAPE,
        pooling=None,
    )
    outputs = _add_shared_head(backbone.output)
    model = models.Model(inputs=backbone.input, outputs=outputs, name=f"{config.MODEL_NAME}_wildfire")
    return model, backbone, len(backbone.layers)


def compile_model(model: tf.keras.Model, learning_rate: float):
    metrics = [
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=metrics)
    return model
