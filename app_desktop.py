"""Real-time desktop Driver Drowsiness Detection application using OpenCV."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

import config
from src.alerts import AudioAlertManager, SessionLogger
from src.inference import HybridDrowsinessDetector


def open_video_source(source: str | int) -> cv2.VideoCapture:
    """Open webcam index (preferring DirectShow on Windows) or video file path."""
    if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
        idx = int(source)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(idx)
    return cv2.VideoCapture(str(source))


def run_desktop(
    source: str | int = 0,
    model_path: Path | None = None,
    enable_audio: bool = True,
    max_frames: int = 0,
) -> None:
    """Run the OpenCV real-time monitoring loop."""
    config.ensure_directories()
    detector = HybridDrowsinessDetector(model_path=model_path)
    audio = AudioAlertManager(enable_audio=enable_audio)
    logger = SessionLogger()

    cap = open_video_source(source)
    if not cap.isOpened():
        detector.close()
        audio.close()
        raise RuntimeError(f"Could not open video source: {source}")

    window_name = "SafeDrive AI - Driver Drowsiness Monitor"
    frame_count = 0
    prev_ts = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
                frame = cv2.flip(frame, 1)

            result = detector.process_frame(frame, input_color="BGR", draw_overlay=True)
            vis = result.annotated_frame if result.annotated_frame is not None else frame

            now = time.perf_counter()
            dt = max(now - prev_ts, 1e-6)
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if frame_count > 0 else (1.0 / dt)
            prev_ts = now
            frame_count += 1

            audio.trigger(result.alert_level)
            if result.alert_level > 0:
                logger.log_event(
                    status=result.status,
                    alert_level=result.alert_level,
                    ear=result.ear,
                    mar=result.mar,
                    perclos=result.perclos,
                    cnn_eye_closed_prob=result.cnn_eye_closed_prob,
                    cnn_yawn_prob=result.cnn_yawn_prob,
                    duration_sec=result.drowsy_duration_sec,
                )

            h, w = vis.shape[:2]
            mute_txt = "MUTED" if audio.muted else "AUDIO ON"
            cv2.putText(
                vis,
                f"FPS: {fps:.1f} | {mute_txt} | [M] Mute [R] Reset [Q] Quit",
                (16, max(h - 16, 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 220, 235),
                1,
            )

            cv2.imshow(window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                audio.toggle_mute()
            elif key == ord("r"):
                detector.reset()
                audio.stop()

            if max_frames > 0 and frame_count >= max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        audio.close()
        detector.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeDrive AI Desktop Monitor")
    parser.add_argument("--source", default="0", help="Camera index (e.g. 0) or video file path")
    parser.add_argument("--model-path", type=Path, default=None, help="Optional model override path")
    parser.add_argument("--no-audio", action="store_true", help="Disable audio alerts")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit for testing")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_desktop(
        source=args.source,
        model_path=args.model_path,
        enable_audio=not args.no_audio,
        max_frames=args.max_frames,
    )
