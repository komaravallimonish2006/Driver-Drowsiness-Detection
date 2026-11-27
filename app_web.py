"""Flask web dashboard, mobile PWA server, and REST/MJPEG inference API for SafeDrive AI."""

from __future__ import annotations

import argparse
import atexit
import base64
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
import numpy as np

import config
from src.alerts import AudioAlertManager, SessionLogger
from src.inference import HybridDrowsinessDetector


def _load_evaluation_summary() -> Dict:
    if config.EVALUATION_REPORT_PATH.exists() and config.EVALUATION_REPORT_PATH.stat().st_size > 0:
        try:
            with open(config.EVALUATION_REPORT_PATH, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            trained = report.get("trained_model") or {}
            baseline = report.get("baseline_model") or {}
            return {
                "available": True,
                "trained_accuracy_pct": trained.get("accuracy_pct"),
                "binary_accuracy_pct": (trained.get("binary_drowsiness") or {}).get("accuracy_pct"),
                "macro_f1_pct": round(float(trained.get("macro_f1", 0.0)) * 100.0, 2),
                "baseline_accuracy_pct": baseline.get("accuracy_pct"),
                "accuracy_gain_pct": report.get("accuracy_gain_pct"),
                "latency_ms": trained.get("latency_ms_per_image"),
                "model_size_mb": trained.get("model_size_mb"),
            }
        except Exception:
            pass
    return {"available": False}


def _make_standby_frame(message: str = "CAMERA STANDBY - USE PHONE CAMERA OR UPLOAD IMAGE") -> np.ndarray:
    canvas = np.zeros((480, 720, 3), dtype=np.uint8)
    canvas[:, :] = (16, 22, 33)
    cv2.rectangle(canvas, (20, 20), (700, 460), (45, 70, 100), 2)
    cv2.putText(canvas, "SafeDrive AI Live Stream", (185, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2)
    cv2.putText(canvas, message, (60, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (203, 213, 225), 1)
    return canvas


def get_local_lan_ips() -> List[str]:
    """Discover active LAN IPv4 addresses for mobile connection instructions and SAN certs."""
    ips = set()
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ips.add(sock.getsockname()[0])
        sock.close()
    except Exception:
        pass
    try:
        _, _, addr_list = socket.gethostbyname_ex(socket.gethostname())
        for addr in addr_list:
            if not addr.startswith("127."):
                ips.add(addr)
    except Exception:
        pass
    return sorted(ips)


def ensure_self_signed_cert(certs_dir: Path = config.CERTS_DIR) -> Tuple[Path, Path]:
    """Generate a local HTTPS certificate (with LAN IP SANs) for mobile getUserMedia access."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    certs_dir.mkdir(parents=True, exist_ok=True)
    cert_path = certs_dir / "safedrive_cert.pem"
    key_path = certs_dir / "safedrive_key.pem"

    lan_ips = get_local_lan_ips()
    san_entries: List[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    for ip_str in lan_ips:
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            pass

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SafeDrive AI Local")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as kf:
        kf.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    with open(cert_path, "wb") as cf:
        cf.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def create_app(
    camera_index: int = 0,
    enable_audio: Optional[bool] = None,
    load_cnn: bool = True,
    model_path: Optional[Path] = None,
) -> Flask:
    """Create and configure the SafeDrive AI Flask & Mobile PWA application."""
    config.ensure_directories()
    if enable_audio is None:
        enable_audio = not bool(
            os.environ.get("HEADLESS") == "1"
            or os.environ.get("RENDER")
            or os.environ.get("VERCEL")
        )
    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "templates"),
        static_folder=str(config.BASE_DIR / "static"),
    )

    detector = HybridDrowsinessDetector(model_path=model_path, load_cnn=load_cnn)
    audio = AudioAlertManager(enable_audio=enable_audio)
    logger = SessionLogger()

    detector_lock = threading.Lock()
    state_lock = threading.Lock()
    mobile_fps_state = {"last_ts": 0.0, "fps": 0.0}
    latest_telemetry: Dict = {
        "face_detected": False,
        "status": "MONITORING",
        "alert_level": 0,
        "is_drowsy": False,
        "ear": 0.0,
        "mar": 0.0,
        "head_tilt": 0.0,
        "perclos": 0.0,
        "cnn_eye_closed_prob": 0.0,
        "cnn_yawn_prob": 0.0,
        "fused_eye_score": 0.0,
        "fused_yawn_score": 0.0,
        "blink_count": 0,
        "yawn_count": 0,
        "drowsy_duration_sec": 0.0,
        "fps": 0.0,
        "camera_active": False,
        "luminance": 0.0,
        "low_light_active": False,
        "landmark_backend": detector.landmark_detector.backend,
    }

    def generate_frames():
        cap = (
            cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if sys.platform.startswith("win")
            else cv2.VideoCapture(camera_index)
        )
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            standby = _make_standby_frame()
            ok, buf = cv2.imencode(".jpg", standby)
            frame_bytes = buf.tobytes() if ok else b""
            while True:
                with state_lock:
                    latest_telemetry["camera_active"] = False
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
                time.sleep(0.5)

        prev_ts = time.perf_counter()
        fps = 0.0
        try:
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    time.sleep(0.05)
                    continue

                frame = cv2.flip(frame, 1)
                with detector_lock:
                    result = detector.process_frame(frame, input_color="BGR", draw_overlay=True)
                vis = result.annotated_frame if result.annotated_frame is not None else frame

                now = time.perf_counter()
                dt = max(now - prev_ts, 1e-6)
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                prev_ts = now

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

                with state_lock:
                    latest_telemetry.update(result.to_telemetry_dict())
                    latest_telemetry["fps"] = round(fps, 1)
                    latest_telemetry["camera_active"] = True

                ok, buffer = cv2.imencode(".jpg", vis)
                if not ok:
                    continue
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
        finally:
            cap.release()
            audio.stop()

    @app.route("/")
    def index():
        return render_template("index.html", evaluation=_load_evaluation_summary())

    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": detector.model is not None,
                "model_name": detector.model_path.name if detector.model_path else "none",
                "landmark_backend": detector.landmark_detector.backend,
            }
        )

    @app.route("/manifest.json")
    def pwa_manifest():
        return send_from_directory(
            str(config.BASE_DIR / "static"),
            "manifest.json",
            mimetype="application/manifest+json",
        )

    @app.route("/sw.js")
    def pwa_service_worker():
        return send_from_directory(
            str(config.BASE_DIR / "static"),
            "sw.js",
            mimetype="application/javascript",
        )

    @app.route("/video_feed")
    def video_feed():
        return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/status")
    def api_status():
        with state_lock:
            payload = dict(latest_telemetry)
        payload["muted"] = audio.muted
        payload["audio_backend"] = audio.backend
        payload["model_loaded"] = detector.model is not None
        payload["model_name"] = detector.model_path.name if detector.model_path else "none"
        payload["tunnel_url"] = app.config.get("TUNNEL_URL")
        payload["evaluation"] = _load_evaluation_summary()
        return jsonify(payload)

    @app.route("/api/logs")
    def api_logs():
        return jsonify({"events": logger.read_recent(limit=25)})

    @app.route("/api/toggle_mute", methods=["POST"])
    def api_toggle_mute():
        muted = audio.toggle_mute()
        return jsonify({"muted": muted})

    @app.route("/api/reset_session", methods=["POST"])
    def api_reset_session():
        with detector_lock:
            detector.reset()
        audio.stop()
        with state_lock:
            latest_telemetry["status"] = "MONITORING"
            latest_telemetry["alert_level"] = 0
            latest_telemetry["is_drowsy"] = False
            latest_telemetry["blink_count"] = 0
            latest_telemetry["yawn_count"] = 0
            latest_telemetry["perclos"] = 0.0
            latest_telemetry["drowsy_duration_sec"] = 0.0
            mobile_fps_state["last_ts"] = 0.0
            mobile_fps_state["fps"] = 0.0
        return jsonify({"ok": True})

    @app.route("/api/process_frame", methods=["POST"])
    def api_process_frame():
        """Process a mobile browser front-camera JPEG frame and return live telemetry + overlay."""
        file_obj = request.files.get("frame") or request.files.get("image")
        raw_bytes = file_obj.read() if file_obj is not None else request.get_data()
        if not raw_bytes:
            return jsonify({"error": "No frame data provided"}), 400

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Invalid or unreadable image frame"}), 400

        low_light_mode = request.args.get("low_light_mode") or request.form.get("low_light_mode") or "auto"

        with detector_lock:
            result = detector.process_frame(
                img,
                input_color="BGR",
                draw_overlay=False,
                low_light_mode=low_light_mode,
            )

        now = time.perf_counter()
        prev = mobile_fps_state["last_ts"]
        if prev > 0:
            dt = max(now - prev, 1e-3)
            inst_fps = min(60.0, 1.0 / dt)
            mobile_fps_state["fps"] = (
                0.75 * mobile_fps_state["fps"] + 0.25 * inst_fps
                if mobile_fps_state["fps"] > 0
                else inst_fps
            )
        mobile_fps_state["last_ts"] = now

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

        payload = result.to_telemetry_dict()
        payload["fps"] = round(mobile_fps_state["fps"], 1)
        payload["camera_active"] = True
        with state_lock:
            latest_telemetry.update(payload)
        return jsonify(payload)

    @app.route("/api/analyze_image", methods=["POST"])
    def api_analyze_image():
        file_obj = request.files.get("image")
        if file_obj is None:
            return jsonify({"error": "No image file provided under form field 'image'"}), 400

        raw = np.frombuffer(file_obj.read(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Invalid or unreadable image file"}), 400

        low_light_mode = request.args.get("low_light_mode") or request.form.get("low_light_mode") or "auto"
        with detector_lock:
            result = detector.analyze_static_image(img, input_color="BGR", low_light_mode=low_light_mode)
        vis = result.annotated_frame if result.annotated_frame is not None else img
        ok, encoded = cv2.imencode(".jpg", vis)
        b64 = base64.b64encode(encoded.tobytes()).decode("ascii") if ok else ""

        payload = result.to_telemetry_dict()
        payload["annotated_image_b64"] = f"data:image/jpeg;base64,{b64}" if b64 else ""
        with state_lock:
            latest_telemetry.update(result.to_telemetry_dict())
        return jsonify(payload)

    return app


app = create_app()


CLOUDFLARED_DOWNLOAD_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
)
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def find_available_port(preferred_port: int, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    """Return `preferred_port` if free, otherwise the next available TCP port."""
    for offset in range(max_tries):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def ensure_cloudflared(binary_path: Path = config.CLOUDFLARED_PATH) -> Path:
    """Locate system cloudflared or download the official binary into tools/cloudflared.exe."""
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    if binary_path.exists() and binary_path.stat().st_size > 1_000_000:
        return binary_path

    binary_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[TUNNEL] Downloading cloudflared to {binary_path}...")
    urllib.request.urlretrieve(CLOUDFLARED_DOWNLOAD_URL, str(binary_path))
    return binary_path


def start_cloudflare_tunnel(
    local_port: int,
    scheme: str = "http",
    timeout_sec: float = 25.0,
) -> Tuple[subprocess.Popen, Optional[str]]:
    """Launch a Cloudflare Quick Tunnel and wait up to `timeout_sec` for its public HTTPS URL."""
    bin_path = ensure_cloudflared()
    cmd = [
        str(bin_path),
        "tunnel",
        "--no-autoupdate",
        "--url",
        f"{scheme}://127.0.0.1:{local_port}",
    ]
    if scheme == "https":
        cmd.append("--no-tls-verify")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    found_url: Dict[str, Optional[str]] = {"url": None}
    ready_evt = threading.Event()

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            m = _TRYCLOUDFLARE_RE.search(line)
            if m and found_url["url"] is None:
                found_url["url"] = m.group(0)
                ready_evt.set()

    threading.Thread(target=_reader, daemon=True).start()
    atexit.register(lambda: proc.terminate() if proc.poll() is None else None)
    ready_evt.wait(timeout=timeout_sec)
    return proc, found_url["url"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SafeDrive AI Mobile PWA & Web Server")
    parser.add_argument("--host", default=config.WEB_HOST, help="Bind host (use 0.0.0.0 for LAN/mobile)")
    parser.add_argument("--port", type=int, default=config.WEB_PORT, help="Server port")
    parser.add_argument("--https", action="store_true", help="Serve with self-signed HTTPS for LAN mobile camera")
    parser.add_argument("--mobile", action="store_true", help="Enable LAN 0.0.0.0 + self-signed HTTPS + mute host audio")
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Start trusted Cloudflare HTTPS Quick Tunnel for phones (no cert errors or firewall issues)",
    )
    parser.add_argument("--no-audio", action="store_true", help="Disable host PC sound output")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    host = "0.0.0.0" if (args.mobile and not args.tunnel) else args.host
    use_https = bool((args.https or args.mobile) and not args.tunnel)
    disable_host_audio = bool(args.no_audio or args.mobile or args.tunnel)

    bind_host = "127.0.0.1" if host == "0.0.0.0" else host
    port = find_available_port(args.port, host=bind_host) if args.tunnel else args.port
    if port != args.port:
        print(f"[WEB] Port {args.port} is busy; using free port {port}")

    server_app = create_app(enable_audio=not disable_host_audio)

    ssl_ctx = None
    scheme = "http"
    if use_https:
        cert_file, key_file = ensure_self_signed_cert()
        ssl_ctx = (str(cert_file), str(key_file))
        scheme = "https"

    tunnel_proc = None
    if args.tunnel:
        tunnel_proc, tunnel_url = start_cloudflare_tunnel(port, scheme=scheme)
        server_app.config["TUNNEL_URL"] = tunnel_url
        if tunnel_url:
            print(f"\n[MOBILE READY] Open this trusted HTTPS URL on your phone:\n  {tunnel_url}\n")
        else:
            print("[TUNNEL] Tunnel started, waiting for URL assignment...")

    print(f"[WEB] Local PC URL: {scheme}://127.0.0.1:{port}")
    if host == "0.0.0.0":
        for lan_ip in get_local_lan_ips():
            print(f"[MOBILE LAN] {scheme}://{lan_ip}:{port}")

    try:
        server_app.run(host=host, port=port, debug=False, threaded=True, ssl_context=ssl_ctx)
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
