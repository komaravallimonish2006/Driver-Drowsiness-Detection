"""Hybrid driver drowsiness detector fusing CNN ROI classification with EAR/MAR geometry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import os
import config
from src.backend_compat import has_keras, has_tflite_runtime, load_model_compat, predict_proba_compat
from src.data_preprocessing import enhance_low_light_frame, preprocess_roi
from src.vision.ear_mar import (
    TemporalStateTracker,
    calculate_ear,
    calculate_head_tilt,
    calculate_mar,
)
from src.vision.face_landmarks import FaceLandmarkDetector, FaceLandmarksResult
from src.vision.roi_extractor import ExtractedROIs, extract_rois


def _serialize_overlay(
    frame_shape: Tuple[int, ...],
    lm_res: Optional[FaceLandmarksResult],
) -> Optional[Dict]:
    if lm_res is None or not lm_res.detected:
        return None
    h, w = int(frame_shape[0]), int(frame_shape[1])
    return {
        "frame_w": w,
        "frame_h": h,
        "face_bbox": list(lm_res.face_bbox) if lm_res.face_bbox is not None else None,
        "left_eye_pts": lm_res.left_eye_pts.tolist() if lm_res.left_eye_pts is not None else None,
        "right_eye_pts": lm_res.right_eye_pts.tolist() if lm_res.right_eye_pts is not None else None,
        "mouth_pts": lm_res.mouth_pts.tolist() if lm_res.mouth_pts is not None else None,
    }


@dataclass
class DetectionResult:
    """Structured per-frame or per-image inference outcome."""

    face_detected: bool
    status: str
    alert_level: int
    is_drowsy: bool
    ear: float
    mar: float
    head_tilt: float
    perclos: float
    cnn_eye_closed_prob: float
    cnn_yawn_prob: float
    fused_eye_score: float
    fused_yawn_score: float
    blink_count: int
    yawn_count: int
    drowsy_duration_sec: float
    landmark_backend: str
    mode: str = "full_face"
    luminance: float = 0.0
    low_light_active: bool = False
    overlay: Optional[Dict] = None
    roi_class_probs: Dict[str, float] = field(default_factory=dict)
    annotated_frame: Optional[np.ndarray] = None

    def to_telemetry_dict(self) -> Dict:
        return {
            "face_detected": self.face_detected,
            "status": self.status,
            "alert_level": self.alert_level,
            "is_drowsy": self.is_drowsy,
            "ear": round(self.ear, 3),
            "mar": round(self.mar, 3),
            "head_tilt": round(self.head_tilt, 4),
            "perclos": round(self.perclos, 3),
            "cnn_eye_closed_prob": round(self.cnn_eye_closed_prob, 3),
            "cnn_yawn_prob": round(self.cnn_yawn_prob, 3),
            "fused_eye_score": round(self.fused_eye_score, 3),
            "fused_yawn_score": round(self.fused_yawn_score, 3),
            "blink_count": self.blink_count,
            "yawn_count": self.yawn_count,
            "drowsy_duration_sec": self.drowsy_duration_sec,
            "landmark_backend": self.landmark_backend,
            "mode": self.mode,
            "luminance": round(self.luminance, 1),
            "low_light_active": self.low_light_active,
            "overlay": self.overlay,
            "roi_class_probs": {k: round(v, 4) for k, v in self.roi_class_probs.items()},
        }


def _resolve_model_path(model_path: Optional[Path]) -> Optional[Path]:
    if model_path is not None:
        p = Path(model_path)
        return p if p.exists() and p.stat().st_size > 0 else None

    prefer_tflite = (
        os.environ.get("USE_TFLITE", "").strip() == "1"
        or (not has_keras() and has_tflite_runtime())
    )
    candidates = (
        (
            config.TRAINED_MODEL_TFLITE_PATH,
            config.TRAINED_MODEL_KERAS_PATH,
            config.TRAINED_MODEL_H5_PATH,
            config.BASELINE_MODEL_PATH,
        )
        if prefer_tflite
        else (
            config.TRAINED_MODEL_KERAS_PATH,
            config.TRAINED_MODEL_H5_PATH,
            config.TRAINED_MODEL_TFLITE_PATH,
            config.BASELINE_MODEL_PATH,
        )
    )
    for candidate in candidates:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


class HybridDrowsinessDetector:
    """Combines MediaPipe/Haar landmarks, ROI CNN predictions, and temporal EAR/MAR smoothing."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        prefer_mediapipe: bool = True,
        load_cnn: bool = True,
        cnn_eye_weight: float = config.CNN_EYE_WEIGHT,
        ear_weight: float = config.EAR_WEIGHT,
        cnn_yawn_weight: float = config.CNN_YAWN_WEIGHT,
        mar_weight: float = config.MAR_WEIGHT,
    ) -> None:
        self.cnn_eye_weight = cnn_eye_weight
        self.ear_weight = ear_weight
        self.cnn_yawn_weight = cnn_yawn_weight
        self.mar_weight = mar_weight

        self.model = None
        self.model_path = _resolve_model_path(model_path) if load_cnn else None
        self.img_size = config.IMG_SIZE
        self.apply_clahe = config.APPLY_CLAHE
        self.normalize_mode = config.NORMALIZE_MODE

        if load_cnn and self.model_path is not None:
            self.model = load_model_compat(self.model_path, compile_model=False)
            in_shape = getattr(self.model, "input_shape", None)
            if isinstance(in_shape, (list, tuple)) and len(in_shape) == 4 and in_shape[1] and in_shape[2]:
                self.img_size = (int(in_shape[1]), int(in_shape[2]))
            if self.model_path.name == config.BASELINE_MODEL_PATH.name:
                self.apply_clahe = False
                self.normalize_mode = "zero_one"

        self.landmark_detector = FaceLandmarkDetector(prefer_mediapipe=prefer_mediapipe)
        self.tracker = TemporalStateTracker()

    def reset(self) -> None:
        """Reset temporal counters and PERCLOS rolling history."""
        self.tracker.reset()

    def classify_roi_image(self, roi_image: np.ndarray, input_color: str = "BGR") -> Dict:
        """Run direct 4-class CNN classification on a single cropped eye or mouth ROI."""
        if self.model is None:
            raise RuntimeError("No trained CNN model is loaded.")

        tensor = preprocess_roi(
            roi_image,
            target_size=self.img_size,
            input_color=input_color,
            apply_clahe=self.apply_clahe,
            normalize_mode=self.normalize_mode,
        )
        probs = predict_proba_compat(self.model, tensor)[0]
        pred_idx = int(np.argmax(probs))
        pred_cls = config.CLASS_NAMES[pred_idx]
        prob_map = {cls: float(probs[i]) for i, cls in enumerate(config.CLASS_NAMES)}
        return {
            "predicted_class": pred_cls,
            "predicted_index": pred_idx,
            "confidence": float(probs[pred_idx]),
            "probabilities": prob_map,
            "is_drowsy": pred_cls in config.DROWSY_CLASS_NAMES,
        }

    def _predict_rois_batch(self, rois: ExtractedROIs, input_color: str) -> Tuple[Optional[float], Optional[float]]:
        """Batch left_eye, right_eye, and mouth ROIs into a single CNN forward pass."""
        if self.model is None:
            return None, None

        batch_tensors: List[np.ndarray] = []
        tags: List[str] = []
        for tag, crop in (("eye", rois.left_eye), ("eye", rois.right_eye), ("mouth", rois.mouth)):
            if crop is not None and crop.size > 0:
                batch_tensors.append(
                    preprocess_roi(
                        crop,
                        target_size=self.img_size,
                        input_color=input_color,
                        apply_clahe=self.apply_clahe,
                        normalize_mode=self.normalize_mode,
                    )
                )
                tags.append(tag)

        if not batch_tensors:
            return None, None

        probs = predict_proba_compat(self.model, np.stack(batch_tensors, axis=0), batch_size=len(batch_tensors))
        eye_probs: List[float] = []
        mouth_probs: List[float] = []

        idx_closed, idx_open = config.EYE_CLASS_INDICES
        idx_noyawn, idx_yawn = config.MOUTH_CLASS_INDICES
        for tag, p in zip(tags, probs):
            if tag == "eye":
                denom = max(float(p[idx_closed] + p[idx_open]), 1e-6)
                eye_probs.append(float(p[idx_closed]) / denom)
            else:
                denom = max(float(p[idx_noyawn] + p[idx_yawn]), 1e-6)
                mouth_probs.append(float(p[idx_yawn]) / denom)

        cnn_eye_closed = float(np.mean(eye_probs)) if eye_probs else None
        cnn_yawn = float(np.mean(mouth_probs)) if mouth_probs else None
        return cnn_eye_closed, cnn_yawn

    @staticmethod
    def _ear_to_closed_score(ear: float) -> float:
        return float(np.clip((config.EAR_THRESHOLD + 0.05 - ear) / 0.12, 0.0, 1.0))

    @staticmethod
    def _mar_to_yawn_score(mar: float) -> float:
        return float(np.clip((mar - (config.MAR_THRESHOLD - 0.10)) / 0.25, 0.0, 1.0))

    def process_frame(
        self,
        frame: np.ndarray,
        input_color: str = "BGR",
        draw_overlay: bool = True,
        now: Optional[float] = None,
        low_light_mode: str = "auto",
    ) -> DetectionResult:
        """Process a video frame: apply low-light boost, detect landmarks, run ROI CNN, fuse signals."""
        if frame is None or frame.size == 0:
            return DetectionResult(
                face_detected=False,
                status="NO FRAME",
                alert_level=0,
                is_drowsy=False,
                ear=0.0,
                mar=0.0,
                head_tilt=0.0,
                perclos=0.0,
                cnn_eye_closed_prob=0.0,
                cnn_yawn_prob=0.0,
                fused_eye_score=0.0,
                fused_yawn_score=0.0,
                blink_count=self.tracker.blink_count,
                yawn_count=self.tracker.yawn_count,
                drowsy_duration_sec=0.0,
                landmark_backend=self.landmark_detector.backend,
                annotated_frame=None,
            )

        mode_key = (low_light_mode or "auto").strip().lower()
        if mode_key == "off":
            proc_frame = frame
            luminance = float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY if input_color.upper() == "BGR" else cv2.COLOR_RGB2GRAY)))
            low_light_active = False
        else:
            proc_frame, luminance, low_light_active = enhance_low_light_frame(
                frame,
                input_color=input_color,
                brightness_threshold=config.LOW_LIGHT_THRESHOLD,
                force=(mode_key == "always"),
            )

        annotated = proc_frame.copy() if draw_overlay else None
        lm_res: FaceLandmarksResult = self.landmark_detector.detect(proc_frame, input_color=input_color)
        if not lm_res.detected:
            if annotated is not None:
                cv2.putText(
                    annotated,
                    "NO FACE DETECTED",
                    (24, 46),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 200, 255),
                    2,
                )
            return DetectionResult(
                face_detected=False,
                status="NO FACE DETECTED",
                alert_level=0,
                is_drowsy=False,
                ear=float(self.tracker.ear_ema or 0.0),
                mar=float(self.tracker.mar_ema or 0.0),
                head_tilt=0.0,
                perclos=float(sum(self.tracker.eye_history) / len(self.tracker.eye_history))
                if self.tracker.eye_history
                else 0.0,
                cnn_eye_closed_prob=0.0,
                cnn_yawn_prob=0.0,
                fused_eye_score=0.0,
                fused_yawn_score=0.0,
                blink_count=self.tracker.blink_count,
                yawn_count=self.tracker.yawn_count,
                drowsy_duration_sec=0.0,
                landmark_backend=lm_res.backend,
                luminance=luminance,
                low_light_active=low_light_active,
                annotated_frame=annotated,
            )

        ear: Optional[float] = None
        mar: Optional[float] = None
        head_tilt = 0.0
        if lm_res.left_eye_pts is not None and lm_res.right_eye_pts is not None:
            ear = 0.5 * (calculate_ear(lm_res.left_eye_pts) + calculate_ear(lm_res.right_eye_pts))
        if lm_res.mouth_pts is not None:
            mar = calculate_mar(lm_res.mouth_pts)
        if lm_res.landmarks_norm is not None:
            head_tilt = calculate_head_tilt(lm_res.landmarks_norm)

        rois = extract_rois(proc_frame, lm_res)
        cnn_eye_closed, cnn_yawn = self._predict_rois_batch(rois, input_color=input_color)

        # Fuse CNN + geometric cues gracefully even if one modality is absent
        if cnn_eye_closed is not None and ear is not None:
            fused_eye = self.cnn_eye_weight * cnn_eye_closed + self.ear_weight * self._ear_to_closed_score(ear)
        elif cnn_eye_closed is not None:
            fused_eye = cnn_eye_closed
        elif ear is not None:
            fused_eye = self._ear_to_closed_score(ear)
        else:
            fused_eye = 0.0

        if cnn_yawn is not None and mar is not None:
            fused_yawn = self.cnn_yawn_weight * cnn_yawn + self.mar_weight * self._mar_to_yawn_score(mar)
        elif cnn_yawn is not None:
            fused_yawn = cnn_yawn
        elif mar is not None:
            fused_yawn = self._mar_to_yawn_score(mar)
        else:
            fused_yawn = 0.0

        eye_closed_frame = fused_eye >= config.EYE_DROWSY_PROB_THRESHOLD
        yawn_frame = fused_yawn >= config.YAWN_DROWSY_PROB_THRESHOLD

        t_status = self.tracker.update(
            ear=ear,
            mar=mar,
            head_tilt=head_tilt,
            eye_closed_fused=eye_closed_frame,
            yawning_fused=yawn_frame,
            now=now,
        )

        if annotated is not None:
            self._draw_overlay(
                annotated,
                lm_res,
                rois,
                t_status.status,
                t_status.alert_level,
                t_status.ear_smoothed,
                t_status.mar_smoothed,
                t_status.perclos,
                float(cnn_eye_closed or 0.0),
                float(cnn_yawn or 0.0),
            )

        return DetectionResult(
            face_detected=True,
            status=t_status.status,
            alert_level=t_status.alert_level,
            is_drowsy=t_status.alert_level > 0,
            ear=float(ear if ear is not None else t_status.ear_smoothed),
            mar=float(mar if mar is not None else t_status.mar_smoothed),
            head_tilt=float(head_tilt),
            perclos=t_status.perclos,
            cnn_eye_closed_prob=float(cnn_eye_closed if cnn_eye_closed is not None else fused_eye),
            cnn_yawn_prob=float(cnn_yawn if cnn_yawn is not None else fused_yawn),
            fused_eye_score=float(fused_eye),
            fused_yawn_score=float(fused_yawn),
            blink_count=t_status.blink_count,
            yawn_count=t_status.yawn_count,
            drowsy_duration_sec=t_status.drowsy_duration_sec,
            landmark_backend=lm_res.backend,
            luminance=luminance,
            low_light_active=low_light_active,
            overlay=_serialize_overlay(proc_frame.shape, lm_res),
            annotated_frame=annotated,
        )

    def analyze_static_image(
        self,
        image: np.ndarray,
        input_color: str = "BGR",
        low_light_mode: str = "auto",
    ) -> DetectionResult:
        """Analyze either a full-face photo (via landmarks+ROI) or a cropped eye/mouth ROI."""
        mode_key = (low_light_mode or "auto").strip().lower()
        if mode_key == "off":
            proc_img = image
            luminance = float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if input_color.upper() == "BGR" else cv2.COLOR_RGB2GRAY)))
            low_light_active = False
        else:
            proc_img, luminance, low_light_active = enhance_low_light_frame(
                image,
                input_color=input_color,
                brightness_threshold=config.LOW_LIGHT_THRESHOLD,
                force=(mode_key == "always"),
            )

        lm_res = self.landmark_detector.detect(proc_img, input_color=input_color)
        if lm_res.detected:
            rois = extract_rois(proc_img, lm_res)
            ear = (
                0.5 * (calculate_ear(lm_res.left_eye_pts) + calculate_ear(lm_res.right_eye_pts))
                if lm_res.left_eye_pts is not None and lm_res.right_eye_pts is not None
                else 0.30
            )
            mar = calculate_mar(lm_res.mouth_pts) if lm_res.mouth_pts is not None else 0.20
            head_tilt = calculate_head_tilt(lm_res.landmarks_norm) if lm_res.landmarks_norm is not None else 0.0
            cnn_eye_closed, cnn_yawn = self._predict_rois_batch(rois, input_color=input_color)

            fused_eye = (
                self.cnn_eye_weight * cnn_eye_closed + self.ear_weight * self._ear_to_closed_score(ear)
                if cnn_eye_closed is not None
                else self._ear_to_closed_score(ear)
            )
            fused_yawn = (
                self.cnn_yawn_weight * cnn_yawn + self.mar_weight * self._mar_to_yawn_score(mar)
                if cnn_yawn is not None
                else self._mar_to_yawn_score(mar)
            )
            eye_drowsy = fused_eye >= config.EYE_DROWSY_PROB_THRESHOLD
            yawning = fused_yawn >= config.YAWN_DROWSY_PROB_THRESHOLD
            if eye_drowsy and yawning:
                status, alert_level = "CRITICAL FATIGUE", 3
            elif eye_drowsy:
                status, alert_level = "DROWSY ALERT!", 2
            elif yawning:
                status, alert_level = "YAWN DETECTED", 1
            else:
                status, alert_level = "SAFE", 0

            annotated = proc_img.copy()
            self._draw_overlay(
                annotated,
                lm_res,
                rois,
                status,
                alert_level,
                ear,
                mar,
                1.0 if eye_drowsy else 0.0,
                float(cnn_eye_closed or 0.0),
                float(cnn_yawn or 0.0),
            )
            return DetectionResult(
                face_detected=True,
                status=status,
                alert_level=alert_level,
                is_drowsy=alert_level > 0,
                ear=float(ear),
                mar=float(mar),
                head_tilt=float(head_tilt),
                perclos=1.0 if eye_drowsy else 0.0,
                cnn_eye_closed_prob=float(cnn_eye_closed if cnn_eye_closed is not None else fused_eye),
                cnn_yawn_prob=float(cnn_yawn if cnn_yawn is not None else fused_yawn),
                fused_eye_score=float(fused_eye),
                fused_yawn_score=float(fused_yawn),
                blink_count=0,
                yawn_count=1 if yawning else 0,
                drowsy_duration_sec=0.0,
                landmark_backend=lm_res.backend,
                mode="full_face",
                luminance=luminance,
                low_light_active=low_light_active,
                overlay=_serialize_overlay(proc_img.shape, lm_res),
                annotated_frame=annotated,
            )

        # Fallback for direct cropped eye/mouth ROI test images
        cls_out = self.classify_roi_image(image, input_color=input_color)
        pred = cls_out["predicted_class"]
        is_drowsy = cls_out["is_drowsy"]
        probs = cls_out["probabilities"]
        status = f"ROI: {pred.upper()}"
        alert_level = 2 if pred == "Closed_Eyes" else (1 if pred == "Yawn" else 0)
        return DetectionResult(
            face_detected=False,
            status=status,
            alert_level=alert_level,
            is_drowsy=is_drowsy,
            ear=0.0,
            mar=0.0,
            head_tilt=0.0,
            perclos=1.0 if pred == "Closed_Eyes" else 0.0,
            cnn_eye_closed_prob=float(probs.get("Closed_Eyes", 0.0)),
            cnn_yawn_prob=float(probs.get("Yawn", 0.0)),
            fused_eye_score=float(probs.get("Closed_Eyes", 0.0)),
            fused_yawn_score=float(probs.get("Yawn", 0.0)),
            blink_count=0,
            yawn_count=1 if pred == "Yawn" else 0,
            drowsy_duration_sec=0.0,
            landmark_backend=lm_res.backend,
            mode="roi_crop",
            luminance=luminance,
            low_light_active=low_light_active,
            roi_class_probs=probs,
            annotated_frame=image.copy(),
        )

    @staticmethod
    def _draw_overlay(
        frame: np.ndarray,
        lm_res: FaceLandmarksResult,
        rois: ExtractedROIs,
        status: str,
        alert_level: int,
        ear: float,
        mar: float,
        perclos: float,
        cnn_eye: float,
        cnn_yawn: float,
    ) -> None:
        color = (0, 230, 140) if alert_level == 0 else ((0, 180, 255) if alert_level == 1 else (0, 50, 255))

        if lm_res.face_bbox is not None:
            x1, y1, x2, y2 = lm_res.face_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

        if lm_res.left_eye_pts is not None:
            cv2.polylines(frame, [lm_res.left_eye_pts], True, (0, 255, 200), 1)
        if lm_res.right_eye_pts is not None:
            cv2.polylines(frame, [lm_res.right_eye_pts], True, (0, 255, 200), 1)
        if lm_res.mouth_pts is not None:
            cv2.polylines(frame, [lm_res.mouth_pts], True, (255, 180, 0), 1)

        for box in (rois.left_eye_box, rois.right_eye_box, rois.mouth_box):
            if box is not None:
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (80, 200, 255), 1)

        cv2.rectangle(frame, (12, 12), (380, 140), (15, 20, 28), -1)
        cv2.rectangle(frame, (12, 12), (380, 140), color, 2)
        cv2.putText(frame, f"STATUS: {status}", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
        cv2.putText(
            frame,
            f"EAR: {ear:.2f} | MAR: {mar:.2f} | PERCLOS: {perclos*100:.0f}%",
            (24, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (235, 240, 245),
            1,
        )
        cv2.putText(
            frame,
            f"CNN Closed: {cnn_eye*100:.0f}% | CNN Yawn: {cnn_yawn*100:.0f}%",
            (24, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (180, 220, 255),
            1,
        )

    def close(self) -> None:
        self.landmark_detector.close()

    def __enter__(self) -> "HybridDrowsinessDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
