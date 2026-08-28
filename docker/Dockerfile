FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV and pyttsx3/espeak audio
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    espeak \
    alsa-utils \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY experiments/ ./experiments/
COPY ai/ ./ai/

WORKDIR /app/backend
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
