"""Facial landmark detection using MediaPipe FaceLandmarker Tasks API with OpenCV fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple
import urllib.request

import cv2
import numpy as np

import config
from src.vision.ear_mar import (
    LEFT_EYE_EAR_INDICES,
    MOUTH_MAR_INDICES,
    RIGHT_EYE_EAR_INDICES,
)


FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class FaceLandmarksResult:
    """Detected face bounding box and key facial landmarks in pixel and normalized coordinates."""

    detected: bool
    backend: str
    face_bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    landmarks_norm: Optional[np.ndarray] = None  # (478, 3)
    landmarks_px: Optional[np.ndarray] = None    # (478, 2) int32
    left_eye_pts: Optional[np.ndarray] = None    # (6, 2)
    right_eye_pts: Optional[np.ndarray] = None   # (6, 2)
    mouth_pts: Optional[np.ndarray] = None       # (6, 2)
    blendshapes: Dict[str, float] = field(default_factory=dict)


class FaceLandmarkDetector:
    """Detects facial landmarks via MediaPipe Tasks FaceLandmarker, falling back to OpenCV Haar."""

    def __init__(
        self,
        task_path: Path = config.FACE_LANDMARKER_TASK_PATH,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        prefer_mediapipe: bool = True,
    ) -> None:
        self.task_path = Path(task_path)
        self.backend = "none"
        self._landmarker = None
        self._face_cascade = None

        if prefer_mediapipe:
            self._init_mediapipe(min_detection_confidence, min_tracking_confidence)

        if self._landmarker is None:
            self._init_opencv_fallback()

    def _init_mediapipe(self, min_det_conf: float, min_track_conf: float) -> None:
        try:
            import mediapipe as mp

            if not self.task_path.exists() or self.task_path.stat().st_size == 0:
                self.task_path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(self.task_path))

            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.task_path)),
                running_mode=VisionRunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=min_det_conf,
                min_face_presence_confidence=min_det_conf,
                min_tracking_confidence=min_track_conf,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = FaceLandmarker.create_from_options(options)
            self._mp = mp
            self.backend = "mediapipe_tasks"
        except Exception:
            self._landmarker = None

    def _init_opencv_fallback(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if not cascade.empty():
            self._face_cascade = cascade
            self.backend = "opencv_haar"

    def detect(self, frame: np.ndarray, input_color: str = "BGR") -> FaceLandmarksResult:
        """Detect face landmarks or bounding box on an input frame."""
        if frame is None or frame.size == 0:
            return FaceLandmarksResult(detected=False, backend=self.backend)

        rgb = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if input_color.upper() == "BGR"
            else np.asarray(frame)
        )
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        h, w = rgb.shape[:2]

        if self._landmarker is not None:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = self._landmarker.detect(mp_img)
            if result.face_landmarks:
                lms = result.face_landmarks[0]
                norm = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                px = np.column_stack(
                    [
                        np.clip(np.round(norm[:, 0] * w), 0, max(w - 1, 0)),
                        np.clip(np.round(norm[:, 1] * h), 0, max(h - 1, 0)),
                    ]
                ).astype(np.int32)

                x1, y1 = int(np.min(px[:, 0])), int(np.min(px[:, 1]))
                x2, y2 = int(np.max(px[:, 0])), int(np.max(px[:, 1]))

                left_eye = px[list(LEFT_EYE_EAR_INDICES)]
                right_eye = px[list(RIGHT_EYE_EAR_INDICES)]
                mouth = px[list(MOUTH_MAR_INDICES)]

                return FaceLandmarksResult(
                    detected=True,
                    backend=self.backend,
                    face_bbox=(x1, y1, x2, y2),
                    landmarks_norm=norm,
                    landmarks_px=px,
                    left_eye_pts=left_eye,
                    right_eye_pts=right_eye,
                    mouth_pts=mouth,
                )

        if self._face_cascade is not None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                return FaceLandmarksResult(
                    detected=True,
                    backend="opencv_haar",
                    face_bbox=(int(x), int(y), int(x + fw), int(y + fh)),
                )

        return FaceLandmarksResult(detected=False, backend=self.backend)

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self) -> "FaceLandmarkDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
