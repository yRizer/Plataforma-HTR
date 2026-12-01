# Build a partir da raiz do repositório: docker build -f services/orchestrator/Dockerfile .
# Inclui os modelos (modo sequencial). No modo paralelo os modelos ficam ociosos e só os workers usam GPU.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis,pdf]"
COPY services/preprocessing /app/services/preprocessing
COPY services/line_detection /app/services/line_detection
COPY services/transcription /app/services/transcription
RUN pip install --no-cache-dir /app/services/preprocessing /app/services/line_detection /app/services/transcription
COPY services/orchestrator /app/services/orchestrator
RUN pip install --no-cache-dir "/app/services/orchestrator[sequential,api]"

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
EXPOSE 8100
CMD ["python", "-m", "htr_pipeline", "api"]
