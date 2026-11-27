"""Neural network architecture builders for baseline and transfer-learning CNNs."""

from __future__ import annotations

from typing import Tuple

import config
from src.backend_compat import get_keras


def build_baseline_cnn(
    input_shape: Tuple[int, int, int] = (*config.BASELINE_IMG_SIZE, 3),
    num_classes: int = config.NUM_CLASSES,
):
    """Build the legacy 2-conv baseline CNN architecture for reproducibility/comparison."""
    keras = get_keras()
    layers = keras.layers

    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_cnn",
    )
    return model


def build_drowsiness_cnn(
    input_shape: Tuple[int, int, int] = (*config.IMG_SIZE, 3),
    num_classes: int = config.NUM_CLASSES,
    backbone: str = "mobilenetv2",
    dropout_rate: float = config.DROPOUT_RATE,
    weights: str | None = "imagenet",
):
    """Build a compact, high-accuracy MobileNetV2 transfer-learning classifier.

    Expects inputs normalized to [-1.0, 1.0] via `preprocess_roi(..., normalize_mode="mobilenet")`
    so saved `.keras` and `.h5` files remain 100% portable across TensorFlow and JAX Keras backends.
    """
    keras = get_keras()
    layers = keras.layers

    backbone_key = backbone.lower().strip()
    if backbone_key == "mobilenetv2":
        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
        )
    elif backbone_key == "mobilenetv3large":
        base_model = keras.applications.MobileNetV3Large(
            input_shape=input_shape,
            include_top=False,
            weights=weights,
            include_preprocessing=False,
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    inputs = layers.Input(shape=input_shape, name="roi_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_bn1")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout1")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="head_dense",
    )(x)
    x = layers.BatchNormalization(name="head_bn2")(x)
    x = layers.Dropout(max(0.15, dropout_rate - 0.1), name="head_dropout2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name=f"drowsiness_{backbone_key}")
    return model, base_model


def set_backbone_fine_tuning(
    base_model,
    unfreeze_from_layer: int | None = None,
    keep_batchnorm_frozen: bool = True,
) -> int:
    """Configure backbone layer trainability for Stage 1 (frozen) or Stage 2 (fine-tuning).

    Returns the number of trainable layers inside `base_model`.
    """
    keras = get_keras()
    bn_cls = keras.layers.BatchNormalization

    if unfreeze_from_layer is None:
        base_model.trainable = False
        return 0

    base_model.trainable = True
    trainable_count = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < unfreeze_from_layer:
            layer.trainable = False
        elif keep_batchnorm_frozen and isinstance(layer, bn_cls):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1
    return trainable_count
