"""Central configuration for the Driver Drowsiness Detection project."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

# Data paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DATASET_ROOT = RAW_DATA_DIR / "Dataset"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MANIFEST_PATH = PROCESSED_DATA_DIR / "dataset_manifest.json"
DEFAULT_RAW_ZIP = Path(r"C:\Users\monis\Downloads\archive (5).zip")

# Model paths
MODELS_DIR = BASE_DIR / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_model.h5"
TRAINED_MODEL_KERAS_PATH = MODELS_DIR / "drowsiness_cnn.keras"
TRAINED_MODEL_H5_PATH = MODELS_DIR / "drowsiness_cnn.h5"
TRAINED_MODEL_TFLITE_PATH = MODELS_DIR / "drowsiness_cnn.tflite"
TRAINING_METADATA_PATH = MODELS_DIR / "training_metadata.json"
FACE_LANDMARKER_TASK_PATH = MODELS_DIR / "face_landmarker.task"

# Output paths
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
EVENTS_LOG_PATH = LOGS_DIR / "drowsiness_events.csv"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

# Audio assets
ASSETS_DIR = BASE_DIR / "assets"
SOUNDS_DIR = ASSETS_DIR / "sounds"
SOFT_BEEP_PATH = SOUNDS_DIR / "beep_soft.wav"
URGENT_BEEP_PATH = SOUNDS_DIR / "beep_urgent.wav"
SIREN_ALARM_PATH = SOUNDS_DIR / "car-alarm-siren.mp3"

# Dataset & CNN settings
CLASS_NAMES = ["Closed_Eyes", "No_yawn", "Open_Eyes", "Yawn"]
NUM_CLASSES = len(CLASS_NAMES)
EYE_CLASS_INDICES = (0, 2)    # Closed_Eyes, Open_Eyes
MOUTH_CLASS_INDICES = (1, 3)  # No_yawn, Yawn
DROWSY_CLASS_NAMES = {"Closed_Eyes", "Yawn"}
ALERT_CLASS_NAMES = {"Open_Eyes", "No_yawn"}

IMG_SIZE = (128, 128)
BASELINE_IMG_SIZE = (224, 224)
APPLY_CLAHE = True
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
NORMALIZE_MODE = "mobilenet"  # Scales RGB [0, 255] -> [-1.0, 1.0]

# Training hyperparameters
RANDOM_SEED = 42
BATCH_SIZE = 32
WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 20
WARMUP_LR = 1e-3
FINETUNE_LR = 1.5e-4
LABEL_SMOOTHING = 0.05
DROPOUT_RATE = 0.35

# Vision & Hybrid Detection thresholds
EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.55
HEAD_TILT_THRESHOLD = 0.06
CONSECUTIVE_EYE_FRAMES = 15
CONSECUTIVE_YAWN_FRAMES = 12
PERCLOS_WINDOW_FRAMES = 90
PERCLOS_ALERT_THRESHOLD = 0.35
CNN_EYE_WEIGHT = 0.65
EAR_WEIGHT = 0.35
CNN_YAWN_WEIGHT = 0.65
MAR_WEIGHT = 0.35
EYE_DROWSY_PROB_THRESHOLD = 0.55
YAWN_DROWSY_PROB_THRESHOLD = 0.55

# Alert cooldown / escalation
SOFT_ALERT_SECONDS = 1.2
URGENT_ALERT_SECONDS = 2.5
SIREN_ALERT_SECONDS = 4.5
ALERT_COOLDOWN_SECONDS = 1.5

# Web server & PWA
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
LOW_LIGHT_THRESHOLD = 85.0
CERTS_DIR = BASE_DIR / "certs"
TOOLS_DIR = BASE_DIR / "tools"
CLOUDFLARED_PATH = TOOLS_DIR / "cloudflared.exe"


def ensure_directories() -> None:
    """Create standard project directories if missing (ignoring read-only cloud filesystems)."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        LOGS_DIR,
        PLOTS_DIR,
        REPORTS_DIR,
        SOUNDS_DIR,
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
