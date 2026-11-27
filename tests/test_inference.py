"""Integration tests for ROI extraction, backend compat, hybrid detector, alerts, and Flask API."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np

import config
from app_web import create_app, ensure_self_signed_cert
from src.alerts import AudioAlertManager, SessionLogger
from src.backend_compat import get_backend_name, load_model_compat, predict_proba_compat
from src.inference import HybridDrowsinessDetector
from src.vision.face_landmarks import FaceLandmarksResult
from src.vision.roi_extractor import extract_rois


def test_extract_rois_with_landmarks_and_bbox_fallback():
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    lms = FaceLandmarksResult(
        detected=True,
        backend="synthetic",
        face_bbox=(80, 40, 240, 200),
        left_eye_pts=np.array([[180, 95], [190, 90], [200, 90], [210, 95], [200, 100], [190, 100]]),
        right_eye_pts=np.array([[110, 95], [120, 90], [130, 90], [140, 95], [130, 100], [120, 100]]),
        mouth_pts=np.array([[135, 160], [150, 152], [170, 152], [185, 160], [170, 172], [150, 172]]),
    )
    rois = extract_rois(frame, lms)
    assert rois.left_eye is not None and rois.right_eye is not None and rois.mouth is not None

    bbox_only = FaceLandmarksResult(detected=True, backend="opencv_haar", face_bbox=(80, 40, 240, 200))
    rois_fb = extract_rois(frame, bbox_only)
    assert rois_fb.left_eye is not None and rois_fb.right_eye is not None and rois_fb.mouth is not None


def test_session_logger_and_audio_manager(tmp_path: Path):
    csv_path = tmp_path / "events.csv"
    logger = SessionLogger(log_path=csv_path, min_log_interval_sec=0.0)
    assert logger.log_event("DROWSY ALERT!", 2, 0.14, 0.25, 0.6, 0.92, 0.08, 1.8, monotonic_now=10.0)
    rows = logger.read_recent(limit=5)
    assert len(rows) == 1
    assert rows[0]["status"] == "DROWSY ALERT!"

    audio = AudioAlertManager(enable_audio=False)
    assert audio.trigger(2, now=1.0) is True
    assert audio.toggle_mute() is True
    assert audio.trigger(2, now=5.0) is False


def test_trained_model_and_hybrid_detector_on_real_test_crops():
    model_path = (
        config.TRAINED_MODEL_KERAS_PATH
        if config.TRAINED_MODEL_KERAS_PATH.exists() and config.TRAINED_MODEL_KERAS_PATH.stat().st_size > 0
        else config.TRAINED_MODEL_H5_PATH
    )
    assert model_path.exists() and model_path.stat().st_size > 0
    assert get_backend_name() in {"tensorflow", "jax", "numpy"}

    model = load_model_compat(model_path, compile_model=False)
    dummy = np.zeros((1, *config.IMG_SIZE, 3), dtype=np.float32)
    probs = predict_proba_compat(model, dummy)
    assert probs.shape == (1, config.NUM_CLASSES)
    assert np.isclose(np.sum(probs), 1.0, atol=1e-3)

    with HybridDrowsinessDetector(model_path=model_path, prefer_mediapipe=False) as detector:
        if config.MANIFEST_PATH.exists():
            manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
            test_records = manifest["splits"]["Test"]
            sample_by_class = {}
            for rec in test_records:
                sample_by_class.setdefault(rec["class_name"], rec["path"])
                if len(sample_by_class) == config.NUM_CLASSES:
                    break

            for cls_name, img_path in sample_by_class.items():
                img = cv2.imread(img_path)
                assert img is not None
                out = detector.classify_roi_image(img, input_color="BGR")
                assert out["predicted_class"] in config.CLASS_NAMES
                assert out["is_drowsy"] == (out["predicted_class"] in config.DROWSY_CLASS_NAMES)
        else:
            synthetic = np.full((96, 96, 3), 120, dtype=np.uint8)
            out = detector.classify_roi_image(synthetic, input_color="BGR")
            assert out["predicted_class"] in config.CLASS_NAMES


def test_flask_api_endpoints():
    app = create_app(enable_audio=False, load_cnn=True)
    app.config["TESTING"] = True
    client = app.test_client()

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"SafeDrive" in res_home.data

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.get_json()["status"] == "ok"

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    status_json = res_status.get_json()
    assert "ear" in status_json and "mar" in status_json and status_json["model_loaded"] is True

    res_mute = client.post("/api/toggle_mute")
    assert res_mute.status_code == 200
    assert res_mute.get_json()["muted"] is True

    res_reset = client.post("/api/reset_session")
    assert res_reset.status_code == 200
    assert res_reset.get_json()["ok"] is True

    # Test /api/analyze_image with a real test crop if present, else synthetic JPEG
    test_eye_dir = config.DATASET_ROOT / "Test" / "Closed_Eyes"
    sample_img = next(test_eye_dir.glob("*.jpg"), None) if test_eye_dir.exists() else None
    if sample_img is not None:
        img_bytes = sample_img.read_bytes()
    else:
        ok, buf = cv2.imencode(".jpg", np.full((96, 96, 3), 90, dtype=np.uint8))
        assert ok
        img_bytes = buf.tobytes()

    res_img = client.post(
        "/api/analyze_image",
        data={"image": (io.BytesIO(img_bytes), "eye.jpg")},
        content_type="multipart/form-data",
    )
    assert res_img.status_code == 200
    payload = res_img.get_json()
    assert "status" in payload and "annotated_image_b64" in payload

    # Test PWA manifest & service worker routes
    res_manifest = client.get("/manifest.json")
    assert res_manifest.status_code == 200
    assert res_manifest.get_json()["display"] == "standalone"

    res_sw = client.get("/sw.js")
    assert res_sw.status_code == 200
    assert b"CACHE_NAME" in res_sw.data

    # Test /api/process_frame with a dark synthetic frame triggering low-light boost
    dark_frame = np.full((180, 240, 3), 22, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", dark_frame)
    assert ok
    res_pf = client.post(
        "/api/process_frame?low_light_mode=auto",
        data=encoded.tobytes(),
        content_type="image/jpeg",
    )
    assert res_pf.status_code == 200
    pf_json = res_pf.get_json()
    assert pf_json["low_light_active"] is True
    assert pf_json["luminance"] < 85.0
    assert pf_json["camera_active"] is True


def test_self_signed_https_cert_generation(tmp_path: Path):
    cert_path, key_path = ensure_self_signed_cert(certs_dir=tmp_path)
    assert cert_path.exists() and cert_path.stat().st_size > 0
    assert key_path.exists() and key_path.stat().st_size > 0
