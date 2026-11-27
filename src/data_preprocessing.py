"""Dataset extraction, manifest building, image preprocessing, and augmentation utilities."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

import config


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def compute_md5(file_path: Path) -> str:
    """Compute the MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_dataset_extracted(
    dataset_root: Path = config.DATASET_ROOT,
    zip_path: Path = config.DEFAULT_RAW_ZIP,
) -> Path:
    """Ensure the raw dataset directory is populated, extracting from zip if needed."""
    train_dir = dataset_root / "Train"
    val_dir = dataset_root / "Val"
    test_dir = dataset_root / "Test"
    if train_dir.exists() and val_dir.exists() and test_dir.exists():
        return dataset_root

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_root} and archive missing at {zip_path}"
        )

    extract_target = dataset_root.parent
    extract_target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(extract_target)

    if not (train_dir.exists() and val_dir.exists() and test_dir.exists()):
        raise RuntimeError(
            f"Archive {zip_path} extracted to {extract_target}, "
            f"but expected Train/Val/Test under {dataset_root}"
        )
    return dataset_root


def apply_clahe_rgb(rgb_image: np.ndarray, clip_limit: float = config.CLAHE_CLIP_LIMIT) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization on the LAB L-channel."""
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=config.CLAHE_TILE_GRID)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def compute_frame_luminance(frame: np.ndarray, input_color: str = "BGR") -> float:
    """Compute mean frame luminance (0-255) using perceptual grayscale conversion."""
    if frame is None or frame.size == 0:
        return 0.0
    if frame.ndim == 2:
        return float(np.mean(frame))
    code = cv2.COLOR_BGR2GRAY if input_color.upper() == "BGR" else cv2.COLOR_RGB2GRAY
    gray = cv2.cvtColor(frame, code)
    return float(np.mean(gray))


def enhance_low_light_frame(
    frame: np.ndarray,
    input_color: str = "BGR",
    brightness_threshold: float = 85.0,
    force: bool = False,
) -> Tuple[np.ndarray, float, bool]:
    """Boost dark night-cabin frames with adaptive gamma + LAB-CLAHE prior to face detection.

    Returns `(enhanced_frame_same_color_space, original_luminance, was_enhanced)`.
    """
    if frame is None or frame.size == 0:
        return frame, 0.0, False

    luminance = compute_frame_luminance(frame, input_color=input_color)
    if not force and luminance >= brightness_threshold:
        return frame, luminance, False

    # Adaptive gamma: darker scenes get lower gamma (<1) for stronger shadow lift
    target_norm = 0.45
    src_norm = max(luminance / 255.0, 0.05)
    gamma = float(np.clip(np.log(target_norm) / np.log(src_norm), 0.35, 0.85))

    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    gamma_img = cv2.LUT(frame, lut)

    if gamma_img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=config.CLAHE_TILE_GRID)
        return clahe.apply(gamma_img), luminance, True

    is_bgr = input_color.upper() == "BGR"
    rgb = cv2.cvtColor(gamma_img, cv2.COLOR_BGR2RGB) if is_bgr else gamma_img
    rgb_clahe = apply_clahe_rgb(rgb, clip_limit=1.8)
    out = cv2.cvtColor(rgb_clahe, cv2.COLOR_RGB2BGR) if is_bgr else rgb_clahe
    return out, luminance, True


def ensure_rgb_uint8(image: np.ndarray, input_color: str = "RGB") -> np.ndarray:
    """Convert arbitrary grayscale, RGB/BGR, or RGBA/BGRA arrays into contiguous RGB uint8."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    channels = arr.shape[2]
    if channels == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    if channels == 4:
        code = cv2.COLOR_BGRA2RGB if input_color.upper() == "BGR" else cv2.COLOR_RGBA2RGB
        return cv2.cvtColor(arr, code)
    if channels == 3:
        if input_color.upper() == "BGR":
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return arr
    raise ValueError(f"Unsupported channel count: {channels}")


def preprocess_roi(
    image: np.ndarray,
    target_size: Tuple[int, int] = config.IMG_SIZE,
    input_color: str = "RGB",
    apply_clahe: bool = config.APPLY_CLAHE,
    normalize_mode: str = config.NORMALIZE_MODE,
) -> np.ndarray:
    """Preprocess an eye or mouth ROI image into a normalized float32 tensor (H, W, 3)."""
    rgb = ensure_rgb_uint8(image, input_color=input_color)
    if apply_clahe:
        rgb = apply_clahe_rgb(rgb)

    target_h, target_w = target_size
    src_h, src_w = rgb.shape[:2]
    interp = cv2.INTER_AREA if (src_h > target_h or src_w > target_w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (target_w, target_h), interpolation=interp)

    arr = resized.astype(np.float32)
    if normalize_mode == "mobilenet":
        return (arr / 127.5) - 1.0
    if normalize_mode == "zero_one":
        return arr / 255.0
    if normalize_mode == "uint8":
        return resized
    raise ValueError(f"Unknown normalize_mode: {normalize_mode}")


def load_image_rgb(file_path: Path) -> np.ndarray:
    """Load an image file cleanly as RGB uint8 via Pillow (handles L/RGBA/RGB consistently)."""
    with Image.open(file_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def scan_split_records(
    dataset_root: Path,
    split_name: str,
    class_names: Sequence[str] = config.CLASS_NAMES,
    verify_images: bool = False,
) -> Tuple[List[Dict], List[str]]:
    """Scan a dataset split directory and return image metadata records and any corrupt paths."""
    import io

    split_dir = dataset_root / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory missing: {split_dir}")

    records: List[Dict] = []
    corrupt: List[str] = []

    for label_idx, class_name in enumerate(class_names):
        class_dir = split_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory missing: {class_dir}")

        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            raw_bytes = img_path.read_bytes()
            if verify_images:
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im.verify()
                except Exception:
                    corrupt.append(str(img_path))
                    continue

            records.append(
                {
                    "path": str(img_path),
                    "rel_path": str(img_path.relative_to(dataset_root)).replace("\\", "/"),
                    "split": split_name,
                    "class_name": class_name,
                    "label": label_idx,
                    "md5": hashlib.md5(raw_bytes).hexdigest(),
                }
            )
    return records, corrupt


def build_dataset_manifest(
    dataset_root: Path = config.DATASET_ROOT,
    manifest_path: Path = config.MANIFEST_PATH,
    class_names: Sequence[str] = config.CLASS_NAMES,
    verify_images: bool = True,
) -> Dict:
    """Build and save a leakage-free dataset manifest JSON from Train/Val/Test directories."""
    dataset_root = ensure_dataset_extracted(dataset_root)

    train_records, train_corrupt = scan_split_records(dataset_root, "Train", class_names, verify_images)
    val_records, val_corrupt = scan_split_records(dataset_root, "Val", class_names, verify_images)
    test_records, test_corrupt = scan_split_records(dataset_root, "Test", class_names, verify_images)

    test_hashes = {r["md5"] for r in test_records}
    val_clean = [r for r in val_records if r["md5"] not in test_hashes]
    val_hashes = {r["md5"] for r in val_clean}

    train_clean = [
        r for r in train_records
        if r["md5"] not in test_hashes and r["md5"] not in val_hashes
    ]

    # Mark intra-test unique items for deduplicated evaluation reporting
    seen_test = set()
    test_unique_indices = []
    for idx, rec in enumerate(test_records):
        key = (rec["md5"], rec["label"])
        if key not in seen_test:
            seen_test.add(key)
            test_unique_indices.append(idx)

    def summarize(recs: Iterable[Dict]) -> Dict[str, int]:
        counts = Counter(r["class_name"] for r in recs)
        return {cls: int(counts.get(cls, 0)) for cls in class_names}

    manifest = {
        "dataset_root": str(dataset_root),
        "class_names": list(class_names),
        "corrupt_files": train_corrupt + val_corrupt + test_corrupt,
        "raw_counts": {
            "Train": summarize(train_records),
            "Val": summarize(val_records),
            "Test": summarize(test_records),
        },
        "clean_counts": {
            "Train": summarize(train_clean),
            "Val": summarize(val_clean),
            "Test": summarize(test_records),
        },
        "removed_cross_split_duplicates": {
            "train_excluded": len(train_records) - len(train_clean),
            "val_excluded": len(val_records) - len(val_clean),
            "test_unique_count": len(test_unique_indices),
        },
        "splits": {
            "Train": train_clean,
            "Val": val_clean,
            "Test": test_records,
        },
        "test_unique_indices": test_unique_indices,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def load_or_build_manifest(
    dataset_root: Path = config.DATASET_ROOT,
    manifest_path: Path = config.MANIFEST_PATH,
    force_rebuild: bool = False,
) -> Dict:
    """Load cached dataset manifest or build it if absent."""
    if not force_rebuild and manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("splits", {}).get("Train"):
            first_path = Path(manifest["splits"]["Train"][0]["path"])
            if first_path.exists():
                return manifest
    return build_dataset_manifest(dataset_root=dataset_root, manifest_path=manifest_path)


def load_split_arrays(
    records: Sequence[Dict],
    target_size: Tuple[int, int] = config.IMG_SIZE,
    apply_clahe: bool = config.APPLY_CLAHE,
    normalize_mode: str = config.NORMALIZE_MODE,
    dtype: np.dtype = np.float32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load all images in a split into memory-contiguous arrays (X, y)."""
    n = len(records)
    h, w = target_size
    X = np.empty((n, h, w, 3), dtype=dtype)
    y = np.empty((n,), dtype=np.int32)

    for idx, rec in enumerate(records):
        rgb = load_image_rgb(Path(rec["path"]))
        processed = preprocess_roi(
            rgb,
            target_size=target_size,
            input_color="RGB",
            apply_clahe=apply_clahe,
            normalize_mode=normalize_mode,
        )
        X[idx] = processed.astype(dtype, copy=False)
        y[idx] = int(rec["label"])

    return X, y


def compute_balanced_class_weights(labels: Sequence[int], num_classes: int = config.NUM_CLASSES) -> Dict[int, float]:
    """Compute balanced inverse-frequency class weights."""
    arr = np.asarray(labels, dtype=np.int64)
    total = float(len(arr))
    weights: Dict[int, float] = {}
    for cls_idx in range(num_classes):
        count = float(np.sum(arr == cls_idx))
        weights[cls_idx] = total / (num_classes * max(count, 1.0))
    return weights


if __name__ == "__main__":
    config.ensure_directories()
    m = build_dataset_manifest(verify_images=True)
    print("Manifest built:", config.MANIFEST_PATH)
    print("Clean counts:", json.dumps(m["clean_counts"], indent=2))
    print("Cross-split deduplication:", json.dumps(m["removed_cross_split_duplicates"], indent=2))
