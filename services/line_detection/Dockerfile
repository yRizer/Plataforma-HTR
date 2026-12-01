# Build a partir da raiz do repositório: docker build -f services/line_detection/Dockerfile .
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis]"
COPY services/line_detection /app/services/line_detection
RUN pip install --no-cache-dir /app/services/line_detection

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
CMD ["python", "-m", "htr_line_detection", "worker"]
