# Build a partir da raiz do repositório: docker build -f services/transcription/Dockerfile .
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis]"
COPY services/transcription /app/services/transcription
RUN pip install --no-cache-dir /app/services/transcription

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
CMD ["python", "-m", "htr_transcription", "worker"]
