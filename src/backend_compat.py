"""Cross-environment Keras, TensorFlow, JAX, and LiteRT/TFLite compatibility utilities."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import threading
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


def has_keras() -> bool:
    """Return True if Keras 3 is importable in the active Python environment."""
    return importlib.util.find_spec("keras") is not None


def has_tflite_runtime() -> bool:
    """Return True if LiteRT (`ai_edge_litert`), `tflite_runtime`, or `tensorflow` is importable."""
    return (
        importlib.util.find_spec("ai_edge_litert") is not None
        or importlib.util.find_spec("tflite_runtime") is not None
        or has_tensorflow()
    )


def _create_tflite_interpreter(model_path: str):
    if importlib.util.find_spec("ai_edge_litert") is not None:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    if importlib.util.find_spec("tflite_runtime") is not None:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    if has_tensorflow():
        import tensorflow as tf
        return tf.lite.Interpreter(model_path=model_path)
    raise ImportError("No TFLite runtime available (install ai-edge-litert or tensorflow).")


class TFLiteModelWrapper:
    """Thread-safe wrapper exposing a Keras-like inference interface over a `.tflite` model."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self._lock = threading.Lock()
        self._interpreter = _create_tflite_interpreter(self.model_path)
        self._interpreter.allocate_tensors()
        self._in_details = self._interpreter.get_input_details()[0]
        self._out_details = self._interpreter.get_output_details()[0]
        raw_shape = [int(x) for x in self._in_details["shape"]]
        self.input_shape = tuple([None] + raw_shape[1:]) if len(raw_shape) == 4 else tuple(raw_shape)

    def _run_batch(self, arr: np.ndarray) -> np.ndarray:
        with self._lock:
            cur_shape = tuple(int(x) for x in self._interpreter.get_input_details()[0]["shape"])
            if cur_shape != arr.shape:
                self._interpreter.resize_tensor_input(self._in_details["index"], list(arr.shape))
                self._interpreter.allocate_tensors()
                self._in_details = self._interpreter.get_input_details()[0]
                self._out_details = self._interpreter.get_output_details()[0]
            self._interpreter.set_tensor(self._in_details["index"], arr)
            self._interpreter.invoke()
            out = self._interpreter.get_tensor(self._out_details["index"])
            return np.array(out, dtype=np.float32, copy=True)

    def __call__(self, inputs: np.ndarray, training: bool = False) -> np.ndarray:
        arr = np.ascontiguousarray(inputs, dtype=np.float32)
        return self._run_batch(arr)

    def predict(self, inputs: np.ndarray, batch_size: int = 32, verbose: int = 0) -> np.ndarray:
        arr = np.ascontiguousarray(inputs, dtype=np.float32)
        if arr.shape[0] <= batch_size:
            return self._run_batch(arr)
        chunks = [
            self._run_batch(arr[i : i + batch_size])
            for i in range(0, arr.shape[0], batch_size)
        ]
        return np.concatenate(chunks, axis=0)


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
    """Return the active inference/training backend name."""
    if not has_keras() and has_tflite_runtime():
        return "tflite"
    return configure_keras_backend()


def load_model_compat(model_path: str | Path, compile_model: bool = False) -> Any:
    """Load `.tflite`, `.keras`, or `.h5` models cleanly across LiteRT/TF/JAX backends."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if path.suffix.lower() == ".tflite":
        return TFLiteModelWrapper(path)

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
