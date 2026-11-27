"""Unit tests for data preprocessing, CLAHE normalization, and dataset manifest."""

from __future__ import annotations

import json
import numpy as np
import pytest

import config
from src.data_preprocessing import (
    compute_balanced_class_weights,
    enhance_low_light_frame,
    ensure_rgb_uint8,
    preprocess_roi,
)


def test_ensure_rgb_uint8_handles_grayscale_and_rgba():
    gray = np.full((32, 32), 120, dtype=np.uint8)
    rgb_from_gray = ensure_rgb_uint8(gray)
    assert rgb_from_gray.shape == (32, 32, 3)
    assert rgb_from_gray.dtype == np.uint8

    rgba = np.zeros((24, 24, 4), dtype=np.uint8)
    rgba[:, :, 0] = 200
    rgb_from_rgba = ensure_rgb_uint8(rgba, input_color="RGBA")
    assert rgb_from_rgba.shape == (24, 24, 3)
    assert int(rgb_from_rgba[0, 0, 0]) == 200


def test_preprocess_roi_output_shape_and_ranges():
    bgr_img = np.random.randint(0, 256, size=(80, 60, 3), dtype=np.uint8)
    out_mob = preprocess_roi(bgr_img, target_size=(128, 128), input_color="BGR", apply_clahe=True, normalize_mode="mobilenet")
    assert out_mob.shape == (128, 128, 3)
    assert out_mob.dtype == np.float32
    assert float(out_mob.min()) >= -1.0001
    assert float(out_mob.max()) <= 1.0001

    out_zo = preprocess_roi(bgr_img, target_size=(64, 64), input_color="BGR", apply_clahe=False, normalize_mode="zero_one")
    assert out_zo.shape == (64, 64, 3)
    assert float(out_zo.min()) >= 0.0
    assert float(out_zo.max()) <= 1.0


def test_balanced_class_weights():
    labels = [0, 0, 1, 2, 3, 3, 3, 3]
    weights = compute_balanced_class_weights(labels, num_classes=4)
    assert set(weights.keys()) == {0, 1, 2, 3}
    assert weights[1] > weights[0] > weights[3]


def test_dataset_manifest_is_leakage_free():
    if not config.MANIFEST_PATH.exists():
        pytest.skip("dataset_manifest.json not generated in this environment")
    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    train_hashes = {r["md5"] for r in manifest["splits"]["Train"]}
    val_hashes = {r["md5"] for r in manifest["splits"]["Val"]}
    test_hashes = {r["md5"] for r in manifest["splits"]["Test"]}

    assert len(train_hashes & val_hashes) == 0
    assert len(train_hashes & test_hashes) == 0
    assert len(val_hashes & test_hashes) == 0
    assert len(manifest["splits"]["Test"]) == 1464


def test_enhance_low_light_frame():
    dark = np.full((64, 64, 3), 24, dtype=np.uint8)
    boosted, lum, active = enhance_low_light_frame(dark, input_color="BGR", brightness_threshold=85.0)
    assert active is True
    assert lum == 24.0
    assert float(boosted.mean()) > float(dark.mean())

    bright = np.full((64, 64, 3), 160, dtype=np.uint8)
    same, b_lum, b_active = enhance_low_light_frame(bright, input_color="BGR", brightness_threshold=85.0)
    assert b_active is False
    assert b_lum == 160.0
    assert np.array_equal(same, bright)

    forced, _, f_active = enhance_low_light_frame(bright, input_color="BGR", force=True)
    assert f_active is True
    assert forced.shape == bright.shape
