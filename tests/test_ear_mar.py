"""Unit tests for EAR/MAR geometry and temporal PERCLOS state tracking."""

from __future__ import annotations

import numpy as np
import pytest

from src.vision.ear_mar import (
    TemporalStateTracker,
    calculate_ear,
    calculate_head_tilt,
    calculate_mar,
)


def test_calculate_ear_open_vs_closed():
    open_eye = np.array([
        [0.0, 10.0],
        [3.0, 14.0],
        [7.0, 14.0],
        [10.0, 10.0],
        [7.0, 6.0],
        [3.0, 6.0],
    ])
    closed_eye = np.array([
        [0.0, 10.0],
        [3.0, 10.5],
        [7.0, 10.5],
        [10.0, 10.0],
        [7.0, 9.5],
        [3.0, 9.5],
    ])
    ear_open = calculate_ear(open_eye)
    ear_closed = calculate_ear(closed_eye)
    assert ear_open == pytest.approx(0.8, abs=1e-4)
    assert ear_closed == pytest.approx(0.1, abs=1e-4)
    assert ear_open > ear_closed


def test_calculate_ear_degenerate_zero_width():
    degenerate = np.zeros((6, 2), dtype=np.float64)
    assert calculate_ear(degenerate) == 0.0


def test_calculate_mar_4pt_and_6pt():
    mouth_4pt = np.array([[5.0, 2.0], [5.0, 8.0], [0.0, 5.0], [10.0, 5.0]])
    assert calculate_mar(mouth_4pt) == pytest.approx(0.6, abs=1e-4)

    mouth_6pt = np.array([
        [0.0, 5.0],
        [3.0, 2.0],
        [7.0, 2.0],
        [10.0, 5.0],
        [7.0, 8.0],
        [3.0, 8.0],
    ])
    assert calculate_mar(mouth_6pt) == pytest.approx(0.6, abs=1e-4)


def test_calculate_head_tilt():
    lms = np.zeros((478, 3), dtype=np.float32)
    lms[33, 1] = 0.40
    lms[263, 1] = 0.49
    assert calculate_head_tilt(lms) == pytest.approx(0.09, abs=1e-4)


def test_temporal_state_tracker_blink_and_drowsy_escalation():
    tracker = TemporalStateTracker(
        ear_threshold=0.22,
        mar_threshold=0.55,
        consecutive_eye_threshold=4,
        consecutive_yawn_threshold=3,
        perclos_window=10,
        perclos_threshold=0.5,
    )

    # Normal blink (2 closed frames then open) should count 1 blink without drowsy alert
    for i in range(2):
        st = tracker.update(ear=0.12, mar=0.20, eye_closed_fused=True, yawning_fused=False, now=1.0 + i * 0.1)
        assert st.alert_level == 0
    st = tracker.update(ear=0.32, mar=0.20, eye_closed_fused=False, yawning_fused=False, now=1.3)
    assert st.blink_count == 1
    assert st.status == "SAFE"

    # Prolonged eye closure triggers DROWSY ALERT and escalates duration
    for i in range(5):
        st = tracker.update(ear=0.11, mar=0.20, eye_closed_fused=True, yawning_fused=False, now=2.0 + i * 1.2)
    assert st.is_eye_drowsy is True
    assert st.alert_level >= 2
    assert "DROWSY" in st.status
