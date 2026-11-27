FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_TFLITE=1 \
    HEADLESS=1 \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-render.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-render.txt

COPY config.py app_web.py ./
COPY src/ ./src/
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/drowsiness_cnn.tflite models/face_landmarker.task ./models/
COPY outputs/reports/evaluation_report.json ./outputs/reports/evaluation_report.json

EXPOSE 10000

CMD ["sh", "-c", "gunicorn app_web:app --workers 1 --threads 4 --bind 0.0.0.0:${PORT:-10000} --timeout 120"]
