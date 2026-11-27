"""Eye and Mouth Region-of-Interest (ROI) extraction matching CNN crop framing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.vision.face_landmarks import FaceLandmarksResult


Box = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class ExtractedROIs:
    """Cropped RGB/BGR eye and mouth patches plus their pixel bounding boxes."""

    left_eye: Optional[np.ndarray] = None
    right_eye: Optional[np.ndarray] = None
    mouth: Optional[np.ndarray] = None
    left_eye_box: Optional[Box] = None
    right_eye_box: Optional[Box] = None
    mouth_box: Optional[Box] = None


def _clip_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Optional[Box]:
    cx1 = max(0, min(width - 1, int(x1)))
    cy1 = max(0, min(height - 1, int(y1)))
    cx2 = max(0, min(width, int(x2)))
    cy2 = max(0, min(height, int(y2)))
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    return (cx1, cy1, cx2, cy2)


def _padded_square_box(points: np.ndarray, scale: float, width: int, height: int) -> Optional[Box]:
    min_x = float(np.min(points[:, 0]))
    max_x = float(np.max(points[:, 0]))
    min_y = float(np.min(points[:, 1]))
    max_y = float(np.max(points[:, 1]))

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y, 12.0) * scale
    half = 0.5 * span
    return _clip_box(int(cx - half), int(cy - half), int(cx + half), int(cy + half), width, height)


def _padded_mouth_box(points: np.ndarray, width: int, height: int) -> Optional[Box]:
    min_x = float(np.min(points[:, 0]))
    max_x = float(np.max(points[:, 0]))
    min_y = float(np.min(points[:, 1]))
    max_y = float(np.max(points[:, 1]))

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    w = max(max_x - min_x, 16.0) * 1.45
    h = max(max_y - min_y, w * 0.65) * 1.45
    return _clip_box(int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2), width, height)


def _crop_box(frame: np.ndarray, box: Optional[Box]) -> Optional[np.ndarray]:
    if box is None:
        return None
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def extract_rois(frame: np.ndarray, landmarks: FaceLandmarksResult) -> ExtractedROIs:
    """Extract padded left eye, right eye, and mouth ROIs from a frame and FaceLandmarksResult."""
    if frame is None or frame.size == 0 or not landmarks.detected:
        return ExtractedROIs()

    h, w = frame.shape[:2]

    if landmarks.left_eye_pts is not None and landmarks.right_eye_pts is not None and landmarks.mouth_pts is not None:
        # Scale 1.9x matches MRL / Kaggle eye crop framing (eyebrow + eyelid + corner context)
        le_box = _padded_square_box(landmarks.left_eye_pts, scale=1.95, width=w, height=h)
        re_box = _padded_square_box(landmarks.right_eye_pts, scale=1.95, width=w, height=h)
        m_box = _padded_mouth_box(landmarks.mouth_pts, width=w, height=h)
        return ExtractedROIs(
            left_eye=_crop_box(frame, le_box),
            right_eye=_crop_box(frame, re_box),
            mouth=_crop_box(frame, m_box),
            left_eye_box=le_box,
            right_eye_box=re_box,
            mouth_box=m_box,
        )

    # Heuristic geometric crop fallback from face_bbox (e.g., when only Haar bbox is available)
    if landmarks.face_bbox is not None:
        fx1, fy1, fx2, fy2 = landmarks.face_bbox
        fw = fx2 - fx1
        fh = fy2 - fy1
        re_box = _clip_box(fx1 + int(0.14 * fw), fy1 + int(0.22 * fh), fx1 + int(0.46 * fw), fy1 + int(0.48 * fh), w, h)
        le_box = _clip_box(fx1 + int(0.54 * fw), fy1 + int(0.22 * fh), fx1 + int(0.86 * fw), fy1 + int(0.48 * fh), w, h)
        m_box = _clip_box(fx1 + int(0.26 * fw), fy1 + int(0.62 * fh), fx1 + int(0.74 * fw), fy1 + int(0.92 * fh), w, h)
        return ExtractedROIs(
            left_eye=_crop_box(frame, le_box),
            right_eye=_crop_box(frame, re_box),
            mouth=_crop_box(frame, m_box),
            left_eye_box=le_box,
            right_eye_box=re_box,
            mouth_box=m_box,
        )

    return ExtractedROIs()
