# Build a partir da raiz do repositório: docker build -f services/preprocessing/Dockerfile .
# Só CPU. Uso típico: docker compose run --rm preprocessing pdf2img /data/samples/Ata.pdf --output /data/pipeline/inbox
FROM python:3.11-slim

WORKDIR /app
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[pdf]"
COPY services/preprocessing /app/services/preprocessing
RUN pip install --no-cache-dir /app/services/preprocessing

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "htr_preprocessing"]
CMD ["--help"]
