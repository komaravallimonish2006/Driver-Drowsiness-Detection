# SafeDrive AI — Hybrid Driver Drowsiness Detection System

Real-time, non-intrusive driver fatigue and drowsiness monitoring combining **CLAHE-enhanced MobileNetV2 ROI classification** with **MediaPipe FaceLandmarker EAR/MAR/PERCLOS geometric tracking** and tiered audio-visual alerts.

---

## Verified Benchmark Results (Held-Out Test Split: 1,464 Images)

| Metric | Baseline CNN (`baseline_model.h5`) | Trained MobileNetV2 (`drowsiness_cnn.keras`) | Delta |
|---|---:|---:|---:|
| **4-Class Test Accuracy** | 86.75% | **96.11%** | **+9.36%** |
| **Deduplicated Test Accuracy (1,394 unique)** | 86.44% | **95.98%** | **+9.54%** |
| **Binary Drowsiness Accuracy** (`{Closed_Eyes, Yawn}` vs Alert) | 87.16% | **96.17%** | **+9.01%** |
| **Binary ROC-AUC** | 0.9460 | **0.9974** | +0.0514 |
| **Macro F1-Score** | 83.81% | **95.00%** | **+11.19%** |
| **`Closed_Eyes` Recall** | 59.83% | **87.53%** | **+27.70%** |
| **`Open_Eyes` Recall** | 97.85% | **100.00%** | +2.15% |
| **`Yawn` Recall** | 95.31% | **98.44%** | +3.13% |
| **`No_yawn` Recall** | 94.88% | **98.93%** | +4.05% |
| **Model Size** | 273.64 MB | **9.83 MB** | 27.8x smaller |

- **Best Leakage-Free Validation Accuracy**: **99.81%** (1,540 validation samples)
- **Parameters**: 2,428,100 total parameters (`128x128x3`, LAB-CLAHE + `[-1, 1]` normalization)
- **`.keras` vs `.h5` Parity**: `4.66e-09` max probability difference

Evaluation plots and reports are saved under `outputs/plots/` (`accuracy_loss_curve.png`, `confusion_matrix.png`, `baseline_vs_trained.png`) and `outputs/reports/evaluation_report.json`.

---

## Project Architecture

```
driver-drowsiness-detection/
├── config.py                     # Paths, hyperparameters, EAR/MAR/PERCLOS thresholds
├── app_desktop.py                # OpenCV real-time webcam/video desktop monitor
├── app_web.py                    # Flask dashboard, MJPEG feed, and REST diagnostic API
├── src/
│   ├── backend_compat.py         # Cross-env Keras 3 loader (TensorFlow / JAX backends)
│   ├── data_preprocessing.py     # Dataset extraction, MD5 deduplication, LAB-CLAHE ROI pipeline
│   ├── model_builder.py          # MobileNetV2 transfer learning & baseline CNN definitions
│   ├── train.py                  # Two-stage training (head warmup + fine-tuning)
│   ├── evaluate.py               # Held-out evaluation, ROC-AUC, confusion matrix & charts
│   ├── vision/
│   │   ├── face_landmarks.py     # MediaPipe Tasks FaceLandmarker + OpenCV Haar fallback
│   │   ├── ear_mar.py            # EAR, MAR, head tilt, blink/yawn & PERCLOS tracker
│   │   └── roi_extractor.py      # Eye & mouth ROI cropping matching training distribution
│   ├── inference/
│   │   └── hybrid_detector.py    # Fused CNN ROI + EAR/MAR temporal detector
│   └── alerts/
│       ├── audio_alert.py        # Tiered sound escalation (soft -> urgent -> siren)
│       └── session_logger.py     # Thread-safe CSV event logger
├── templates/index.html          # SafeDrive AI web dashboard UI
├── static/style.css              # Dark cockpit dashboard styling
└── tests/                        # Pytest suite (preprocessing, EAR/MAR, inference, Flask API)
```

---

## Setup & Commands

### 1. Build / Verify Leakage-Free Dataset Manifest
```bash
python -m src.data_preprocessing
```
Extracts `archive (5).zip` if needed, removes exact MD5 cross-split duplicates (`75` from Train, `14` from Val) so Train/Val have zero overlap with Test, and writes `data/processed/dataset_manifest.json`.

### 2. Train Model (requires TensorFlow environment, e.g. Python 3.12)
```bash
py -3.12 -m src.train
```
Runs 5 warmup epochs (`lr=1e-3`) followed by up to 20 fine-tuning epochs (`lr=1.5e-4`, `EarlyStopping`, `ReduceLROnPlateau`) and exports both `models/drowsiness_cnn.keras` and `models/drowsiness_cnn.h5`.

### 3. Evaluate & Generate Comparison Plots
```bash
python -m src.evaluate
```

### 4. Run Desktop Monitor
```bash
python app_desktop.py --source 0
```
Controls: `M` toggle audio mute, `R` reset session counters, `Q` or `Esc` quit.

### 5. Run Web Dashboard & Mobile PWA (Phone Front Camera + Night Mode)
For local PC use:
```bash
python app_web.py
```
Open `http://127.0.0.1:5000`.

For **Mobile Phone Use Anywhere (Recommended — trusted HTTPS, no cert errors or firewall issues)**:
```bash
python app_web.py --tunnel
```
This starts SafeDrive AI on clean local HTTP (`http://127.0.0.1:5000`) AND opens a trusted Cloudflare `https://*.trycloudflare.com` URL you can open directly on Android Chrome or iOS Safari (works on both Wi-Fi and mobile data).

For **Offline/LAN-Only Mobile Use (same Wi-Fi with self-signed cert)**:
```bash
python app_web.py --mobile
```
Open the printed `https://<your-PC-LAN-IP>:5000` URL on your phone browser (accept the self-signed certificate warning once via *Advanced -> Proceed*), tap **Start Front Camera**, and optionally tap **Install App** / **Add to Home Screen**.
- Includes **Auto Low-Light AI Boost** (adaptive gamma + LAB-CLAHE before landmark detection), **Night Fill-Light Halo** screen border toggle, **Screen Wake Lock**, and phone **Web Audio** tiered alerts.

### 6. Deploy Free 24/7 on Render (`render.com`)
This repository includes a lightweight `Dockerfile`, `render.yaml`, `requirements-render.txt`, and `models/drowsiness_cnn.tflite` (`9.08 MB`, running via `ai-edge-litert` to fit Render's 512 MB free tier):
1. Push your latest code to GitHub.
2. Go to **`https://dashboard.render.com` -> New -> Web Service** (or **New -> Blueprint**).
3. Connect **`komaravallimonish2006/Driver-Drowsiness-Detection`**.
4. Render detects `Dockerfile` / `render.yaml` (`Free` plan, health check `/health`) and deploys to `https://<your-service>.onrender.com`.

### 7. Run Tests
```bash
python -m pytest -v -p no:cacheprovider
```
