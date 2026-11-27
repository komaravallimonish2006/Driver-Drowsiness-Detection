"""Cross-environment Keras/TensorFlow/JAX compatibility utilities."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np


_KERAS_MODULE = None
_ACTIVE_BACKEND: Optional[str] = None


def has_tensorflow() -> bool:
    """Return True if TensorFlow is importable in the active Python environment."""
    return importlib.util.find_spec("tensorflow") is not None


def has_jax() -> bool:
    """Return True if JAX is importable in the active Python environment."""
    return importlib.util.find_spec("jax") is not None


def configure_keras_backend() -> str:
    """Select an available Keras backend before importing `keras`."""
    global _ACTIVE_BACKEND
    if _ACTIVE_BACKEND is not None:
        return _ACTIVE_BACKEND

    requested = os.environ.get("KERAS_BACKEND", "").strip().lower()
    if requested:
        _ACTIVE_BACKEND = requested
        return _ACTIVE_BACKEND

    if has_tensorflow():
        os.environ["KERAS_BACKEND"] = "tensorflow"
        _ACTIVE_BACKEND = "tensorflow"
    elif has_jax():
        os.environ["KERAS_BACKEND"] = "jax"
        _ACTIVE_BACKEND = "jax"
    else:
        os.environ["KERAS_BACKEND"] = "numpy"
        _ACTIVE_BACKEND = "numpy"
    return _ACTIVE_BACKEND


def get_keras() -> Any:
    """Lazily import and return the Keras 3 module using the configured backend."""
    global _KERAS_MODULE
    if _KERAS_MODULE is not None:
        return _KERAS_MODULE

    backend = configure_keras_backend()
    if backend == "tensorflow" and has_tensorflow():
        import tensorflow as tf  # noqa: F401
        import keras
    else:
        import keras

    _KERAS_MODULE = keras
    return _KERAS_MODULE


def get_backend_name() -> str:
    """Return the active Keras backend name."""
    return configure_keras_backend()


def load_model_compat(model_path: str | Path, compile_model: bool = False) -> Any:
    """Load a `.keras` or `.h5` model cleanly across TF and JAX Keras backends."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    keras = get_keras()
    try:
        return keras.saving.load_model(str(path), compile=compile_model)
    except Exception:
        if has_tensorflow():
            import tensorflow as tf
            return tf.keras.models.load_model(str(path), compile=compile_model)
        raise


def save_model_compat(
    model: Any,
    keras_path: str | Path | None = None,
    h5_path: str | Path | None = None,
) -> None:
    """Persist model in native `.keras` and/or legacy `.h5` formats."""
    if keras_path is not None:
        kp = Path(keras_path)
        kp.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(kp))
    if h5_path is not None:
        hp = Path(h5_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(hp))


def predict_proba_compat(model: Any, batch: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Run model inference and always return a float32 NumPy array of class probabilities."""
    arr = np.asarray(batch, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.expand_dims(arr, axis=0)
    if arr.shape[0] == 1:
        preds = model(arr, training=False)
        return np.asarray(preds, dtype=np.float32)
    preds = model.predict(arr, batch_size=batch_size, verbose=0)
    return np.asarray(preds, dtype=np.float32)
