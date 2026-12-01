# Build a partir da raiz do repositório: docker build -f services/rag/Dockerfile .
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis]"
COPY services/rag /app/services/rag
RUN pip install --no-cache-dir /app/services/rag

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "htr_rag"]
CMD ["worker"]
