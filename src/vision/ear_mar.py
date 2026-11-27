"""Geometric facial fatigue metrics: EAR, MAR, head tilt, and temporal PERCLOS tracker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Deque, Optional, Sequence, Tuple

import numpy as np

import config


# MediaPipe FaceMesh / FaceLandmarker 468/478-point topology indices
LEFT_EYE_EAR_INDICES = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_EAR_INDICES = (33, 160, 158, 133, 153, 144)

# [left_corner, upper_inner_left, upper_inner_right, right_corner, lower_inner_right, lower_inner_left]
MOUTH_MAR_INDICES = (61, 81, 311, 291, 402, 178)
MOUTH_SIMPLE_INDICES = (13, 14, 61, 291)  # top_inner, bottom_inner, left, right

LEFT_EYE_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
RIGHT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
MOUTH_OUTER_CONTOUR = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)


def _euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(p1, dtype=np.float64) - np.asarray(p2, dtype=np.float64)))


def calculate_ear(eye_points: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered eye landmarks:
    [outer/inner_a, top_1, top_2, outer/inner_b, bottom_2, bottom_1].
    """
    pts = np.asarray(eye_points, dtype=np.float64)
    if pts.shape[0] < 6:
        raise ValueError(f"Expected at least 6 eye points, got {pts.shape[0]}")

    vertical_1 = _euclidean(pts[1], pts[5])
    vertical_2 = _euclidean(pts[2], pts[4])
    horizontal = _euclidean(pts[0], pts[3])
    if horizontal <= 1e-6:
        return 0.0
    return float((vertical_1 + vertical_2) / (2.0 * horizontal))


def calculate_mar(mouth_points: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (MAR) from either 4 or 6 mouth landmarks.

    - 4 points: [top, bottom, left, right] -> ||top - bottom|| / ||left - right||
    - 6 points: [left, top1, top2, right, bottom2, bottom1] -> (||top1-bot1|| + ||top2-bot2||) / (2 * ||left-right||)
    """
    pts = np.asarray(mouth_points, dtype=np.float64)
    if pts.shape[0] == 4:
        horizontal = _euclidean(pts[2], pts[3])
        if horizontal <= 1e-6:
            return 0.0
        return float(_euclidean(pts[0], pts[1]) / horizontal)

    if pts.shape[0] >= 6:
        horizontal = _euclidean(pts[0], pts[3])
        if horizontal <= 1e-6:
            return 0.0
        vertical_1 = _euclidean(pts[1], pts[5])
        vertical_2 = _euclidean(pts[2], pts[4])
        return float((vertical_1 + vertical_2) / (2.0 * horizontal))

    raise ValueError(f"Expected 4 or 6 mouth points, got {pts.shape[0]}")


def calculate_head_tilt(landmarks_norm: np.ndarray) -> float:
    """Compute normalized eye-line vertical roll magnitude using eye outer corners (33, 263)."""
    if landmarks_norm is None or len(landmarks_norm) <= 263:
        return 0.0
    left_y = float(landmarks_norm[33][1])
    right_y = float(landmarks_norm[263][1])
    return abs(left_y - right_y)


@dataclass
class TemporalStatus:
    """Smoothed temporal drowsiness summary for a single frame."""

    status: str
    alert_level: int  # 0=SAFE, 1=SOFT, 2=URGENT, 3=CRITICAL
    is_eye_drowsy: bool
    is_yawning: bool
    is_head_tilted: bool
    ear_smoothed: float
    mar_smoothed: float
    perclos: float
    consecutive_eye_frames: int
    consecutive_yawn_frames: int
    blink_count: int
    yawn_count: int
    drowsy_duration_sec: float


@dataclass
class TemporalStateTracker:
    """Tracks EAR/MAR EMA, blink/yawn counts, PERCLOS, and tiered fatigue alert escalation."""

    ear_threshold: float = config.EAR_THRESHOLD
    mar_threshold: float = config.MAR_THRESHOLD
    head_tilt_threshold: float = config.HEAD_TILT_THRESHOLD
    consecutive_eye_threshold: int = config.CONSECUTIVE_EYE_FRAMES
    consecutive_yawn_threshold: int = config.CONSECUTIVE_YAWN_FRAMES
    perclos_window: int = config.PERCLOS_WINDOW_FRAMES
    perclos_threshold: float = config.PERCLOS_ALERT_THRESHOLD
    ema_alpha: float = 0.45

    eye_history: Deque[int] = field(init=False)
    ear_ema: Optional[float] = None
    mar_ema: Optional[float] = None
    consecutive_eye_frames: int = 0
    consecutive_yawn_frames: int = 0
    blink_count: int = 0
    yawn_count: int = 0
    _in_blink: bool = False
    _in_yawn: bool = False
    _drowsy_started_at: Optional[float] = None

    def __post_init__(self) -> None:
        self.eye_history = deque(maxlen=max(1, self.perclos_window))

    def reset(self) -> None:
        """Reset all temporal counters and rolling windows."""
        self.eye_history.clear()
        self.ear_ema = None
        self.mar_ema = None
        self.consecutive_eye_frames = 0
        self.consecutive_yawn_frames = 0
        self.blink_count = 0
        self.yawn_count = 0
        self._in_blink = False
        self._in_yawn = False
        self._drowsy_started_at = None

    def update(
        self,
        ear: Optional[float],
        mar: Optional[float],
        head_tilt: float = 0.0,
        eye_closed_fused: Optional[bool] = None,
        yawning_fused: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> TemporalStatus:
        """Update rolling state with current frame measurements and return TemporalStatus."""
        ts = time.monotonic() if now is None else now

        if ear is not None:
            self.ear_ema = ear if self.ear_ema is None else (self.ema_alpha * ear + (1 - self.ema_alpha) * self.ear_ema)
        if mar is not None:
            self.mar_ema = mar if self.mar_ema is None else (self.ema_alpha * mar + (1 - self.ema_alpha) * self.mar_ema)

        cur_ear = float(self.ear_ema if self.ear_ema is not None else 0.30)
        cur_mar = float(self.mar_ema if self.mar_ema is not None else 0.20)

        frame_eye_closed = (
            bool(eye_closed_fused)
            if eye_closed_fused is not None
            else (ear is not None and cur_ear < self.ear_threshold)
        )
        frame_yawning = (
            bool(yawning_fused)
            if yawning_fused is not None
            else (mar is not None and cur_mar > self.mar_threshold)
        )

        self.eye_history.append(1 if frame_eye_closed else 0)
        perclos = float(sum(self.eye_history) / len(self.eye_history)) if self.eye_history else 0.0

        # Blink detection on open -> closed -> open transition (short closure < consecutive_eye_threshold)
        if frame_eye_closed:
            self.consecutive_eye_frames += 1
            self._in_blink = True
        else:
            if self._in_blink and 1 <= self.consecutive_eye_frames < self.consecutive_eye_threshold:
                self.blink_count += 1
            self.consecutive_eye_frames = 0
            self._in_blink = False

        if frame_yawning:
            self.consecutive_yawn_frames += 1
            if not self._in_yawn and self.consecutive_yawn_frames >= self.consecutive_yawn_threshold:
                self.yawn_count += 1
                self._in_yawn = True
        else:
            self.consecutive_yawn_frames = 0
            self._in_yawn = False

        is_eye_drowsy = (
            self.consecutive_eye_frames >= self.consecutive_eye_threshold
            or (len(self.eye_history) >= min(30, self.perclos_window) and perclos >= self.perclos_threshold)
        )
        is_yawning = self.consecutive_yawn_frames >= self.consecutive_yawn_threshold
        is_head_tilted = head_tilt > self.head_tilt_threshold

        any_fatigue = is_eye_drowsy or is_yawning or is_head_tilted
        if any_fatigue:
            if self._drowsy_started_at is None:
                self._drowsy_started_at = ts
            drowsy_duration = max(0.0, ts - self._drowsy_started_at)
        else:
            self._drowsy_started_at = None
            drowsy_duration = 0.0

        # Tiered alert level & status text
        if not any_fatigue:
            status = "SAFE"
            alert_level = 0
        else:
            if is_eye_drowsy and is_yawning:
                status = "CRITICAL FATIGUE"
            elif is_eye_drowsy:
                status = "DROWSY ALERT!"
            elif is_yawning:
                status = "YAWN DETECTED"
            else:
                status = "HEAD TILT ALERT"

            if drowsy_duration >= config.SIREN_ALERT_SECONDS or (is_eye_drowsy and is_yawning):
                alert_level = 3
            elif drowsy_duration >= config.URGENT_ALERT_SECONDS or is_eye_drowsy:
                alert_level = 2
            else:
                alert_level = 1

        return TemporalStatus(
            status=status,
            alert_level=alert_level,
            is_eye_drowsy=is_eye_drowsy,
            is_yawning=is_yawning,
            is_head_tilted=is_head_tilted,
            ear_smoothed=round(cur_ear, 4),
            mar_smoothed=round(cur_mar, 4),
            perclos=round(perclos, 4),
            consecutive_eye_frames=self.consecutive_eye_frames,
            consecutive_yawn_frames=self.consecutive_yawn_frames,
            blink_count=self.blink_count,
            yawn_count=self.yawn_count,
            drowsy_duration_sec=round(drowsy_duration, 2),
        )
