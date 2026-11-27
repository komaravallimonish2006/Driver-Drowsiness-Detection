"""Two-stage transfer learning training pipeline for Driver Drowsiness Detection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

import config
from src.backend_compat import get_backend_name, get_keras, has_tensorflow, save_model_compat
from src.data_preprocessing import (
    compute_balanced_class_weights,
    load_or_build_manifest,
    load_split_arrays,
)
from src.model_builder import build_drowsiness_cnn, set_backbone_fine_tuning


def plot_training_curves(
    history_stage1: Dict[str, List[float]],
    history_stage2: Dict[str, List[float]],
    output_path: Path,
) -> bool:
    """Save combined Stage 1 + Stage 2 accuracy and loss curves if matplotlib is available."""
    if plt is None:
        return False

    acc = history_stage1.get("accuracy", []) + history_stage2.get("accuracy", [])
    val_acc = history_stage1.get("val_accuracy", []) + history_stage2.get("val_accuracy", [])
    loss = history_stage1.get("loss", []) + history_stage2.get("loss", [])
    val_loss = history_stage1.get("val_loss", []) + history_stage2.get("val_loss", [])
    epochs = list(range(1, len(acc) + 1))
    split_epoch = len(history_stage1.get("accuracy", []))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, [v * 100 for v in acc], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, [v * 100 for v in val_acc], label="Val Accuracy", marker="s", markersize=3)
    if 0 < split_epoch < len(epochs):
        axes[0].axvline(split_epoch + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    axes[0].axhline(95.0, color="green", linestyle=":", linewidth=1.2, label="95% Target")
    axes[0].set_title("Model Accuracy Across Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(epochs, loss, label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    if 0 < split_epoch < len(epochs):
        axes[1].axvline(split_epoch + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    axes[1].set_title("Model Loss Across Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def make_tf_datasets(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sample_weights_train: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.RANDOM_SEED,
):
    """Create shuffled/augmented tf.data training dataset and deterministic validation dataset."""
    import tensorflow as tf

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=config.NUM_CLASSES).astype(np.float32)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=config.NUM_CLASSES).astype(np.float32)

    def augment_photometric(images, labels, weights):
        imgs = tf.image.random_flip_left_right(images)
        imgs = (imgs + 1.0) * 0.5
        imgs = tf.image.random_brightness(imgs, max_delta=0.14)
        imgs = tf.image.random_contrast(imgs, lower=0.78, upper=1.28)
        imgs = tf.clip_by_value(imgs, 0.0, 1.0)
        imgs = (imgs * 2.0) - 1.0
        return imgs, labels, weights

    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train_oh, sample_weights_train))
    train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=seed, reshuffle_each_iteration=True)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.map(augment_photometric, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val_oh))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def build_training_wrapper(core_model, img_size: Tuple[int, int], seed: int = config.RANDOM_SEED):
    """Wrap the pure inference `core_model` with geometric Keras augmentation active only during training."""
    keras = get_keras()
    layers = keras.layers

    aug = keras.Sequential(
        [
            layers.RandomRotation(0.06, fill_mode="reflect", seed=seed + 10),
            layers.RandomZoom((-0.10, 0.08), fill_mode="reflect", seed=seed + 11),
            layers.RandomTranslation(0.06, 0.06, fill_mode="reflect", seed=seed + 12),
        ],
        name="training_augmentation",
    )
    inp = layers.Input(shape=(*img_size, 3), name="aug_input")
    x = aug(inp)
    out = core_model(x)
    return keras.Model(inputs=inp, outputs=out, name="training_wrapper")


def train_pipeline(
    warmup_epochs: int = config.WARMUP_EPOCHS,
    finetune_epochs: int = config.FINETUNE_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    img_size: Tuple[int, int] = config.IMG_SIZE,
    unfreeze_from: int = 54,
    backbone: str = "mobilenetv2",
    apply_clahe: bool = config.APPLY_CLAHE,
    force_manifest: bool = False,
) -> Dict:
    """Execute end-to-end two-stage training and save clean inference model artifacts."""
    if not has_tensorflow():
        raise RuntimeError(
            "Training requires TensorFlow (`py -3.12 -m src.train`). "
            f"Current Keras backend: {get_backend_name()}."
        )

    import tensorflow as tf

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)
    config.ensure_directories()

    t0 = time.time()
    manifest = load_or_build_manifest(force_rebuild=force_manifest)

    print("[TRAIN] Loading preprocessed Train and Val arrays...")
    X_train, y_train = load_split_arrays(
        manifest["splits"]["Train"],
        target_size=img_size,
        apply_clahe=apply_clahe,
        normalize_mode=config.NORMALIZE_MODE,
    )
    X_val, y_val = load_split_arrays(
        manifest["splits"]["Val"],
        target_size=img_size,
        apply_clahe=apply_clahe,
        normalize_mode=config.NORMALIZE_MODE,
    )
    print(f"[TRAIN] Train shape: {X_train.shape}, Val shape: {X_val.shape}")

    class_weights = compute_balanced_class_weights(y_train, config.NUM_CLASSES)
    sample_weights_train = np.array([class_weights[int(lbl)] for lbl in y_train], dtype=np.float32)

    train_ds, val_ds = make_tf_datasets(
        X_train,
        y_train,
        X_val,
        y_val,
        sample_weights_train,
        batch_size=batch_size,
    )

    keras = get_keras()
    core_model, base_model = build_drowsiness_cnn(
        input_shape=(*img_size, 3),
        num_classes=config.NUM_CLASSES,
        backbone=backbone,
        dropout_rate=config.DROPOUT_RATE,
        weights="imagenet",
    )
    train_model = build_training_wrapper(core_model, img_size=img_size)

    best_ckpt_path = config.MODELS_DIR / "_best_ckpt.keras"

    class CoreModelCheckpoint(keras.callbacks.Callback):
        def __init__(self, path: Path):
            super().__init__()
            self.path = path
            self.best = -1.0

        def on_epoch_end(self, epoch, logs=None):
            val_acc = float((logs or {}).get("val_accuracy", 0.0))
            if val_acc > self.best:
                self.best = val_acc
                core_model.save(str(self.path))

    ckpt_cb = CoreModelCheckpoint(best_ckpt_path)

    # Stage 1: Head warmup with frozen backbone
    set_backbone_fine_tuning(base_model, unfreeze_from_layer=None)
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.WARMUP_LR),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    print(f"[TRAIN] Stage 1 warmup ({warmup_epochs} epochs, lr={config.WARMUP_LR})...")
    hist1 = train_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=warmup_epochs,
        callbacks=[ckpt_cb],
        verbose=2,
    )

    # Stage 2: Unfreeze upper backbone blocks while keeping BatchNorm frozen
    unfrozen_count = set_backbone_fine_tuning(
        base_model,
        unfreeze_from_layer=unfreeze_from,
        keep_batchnorm_frozen=True,
    )
    print(
        f"[TRAIN] Stage 2 fine-tuning ({finetune_epochs} epochs, lr={config.FINETUNE_LR}, "
        f"unfrozen layers={unfrozen_count})..."
    )
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.FINETUNE_LR),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=config.LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    hist2 = train_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        callbacks=[
            ckpt_cb,
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_accuracy",
                mode="max",
                factor=0.4,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                mode="max",
                patience=5,
                verbose=1,
            ),
        ],
        verbose=2,
    )

    if best_ckpt_path.exists():
        best_model = keras.saving.load_model(str(best_ckpt_path), compile=False)
        best_ckpt_path.unlink(missing_ok=True)
    else:
        best_model = core_model

    save_model_compat(
        best_model,
        keras_path=config.TRAINED_MODEL_KERAS_PATH,
        h5_path=config.TRAINED_MODEL_H5_PATH,
    )

    # Verify saved pure inference model on Val set
    val_probs = np.asarray(best_model.predict(X_val, batch_size=64, verbose=0))
    best_val_acc = float(np.mean(np.argmax(val_probs, axis=1) == y_val))

    h1 = {k: [float(v) for v in vals] for k, vals in hist1.history.items()}
    h2 = {k: [float(v) for v in vals] for k, vals in hist2.history.items()}
    plot_training_curves(h1, h2, config.PLOTS_DIR / "accuracy_loss_curve.png")

    elapsed = round(time.time() - t0, 2)
    metadata = {
        "backbone": backbone,
        "input_shape": [*img_size, 3],
        "class_names": config.CLASS_NAMES,
        "apply_clahe": apply_clahe,
        "normalize_mode": config.NORMALIZE_MODE,
        "warmup_epochs": warmup_epochs,
        "finetune_epochs_requested": finetune_epochs,
        "finetune_epochs_ran": len(h2.get("accuracy", [])),
        "unfreeze_from_layer": unfreeze_from,
        "unfrozen_trainable_layers": unfrozen_count,
        "batch_size": batch_size,
        "label_smoothing": config.LABEL_SMOOTHING,
        "class_weights": {str(k): round(v, 4) for k, v in class_weights.items()},
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "best_val_accuracy": round(best_val_acc, 6),
        "total_params": int(best_model.count_params()),
        "training_seconds": elapsed,
        "keras_model_path": str(config.TRAINED_MODEL_KERAS_PATH),
        "h5_model_path": str(config.TRAINED_MODEL_H5_PATH),
        "history_stage1": h1,
        "history_stage2": h2,
    }
    with open(config.TRAINING_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"[TRAIN] Finished in {elapsed}s | Best Val Acc: {best_val_acc*100:.2f}%")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Driver Drowsiness CNN")
    parser.add_argument("--warmup-epochs", type=int, default=config.WARMUP_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--unfreeze-from", type=int, default=54)
    parser.add_argument("--backbone", type=str, default="mobilenetv2")
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--rebuild-manifest", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pipeline(
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        unfreeze_from=args.unfreeze_from,
        backbone=args.backbone,
        apply_clahe=not args.no_clahe,
        force_manifest=args.rebuild_manifest,
    )
