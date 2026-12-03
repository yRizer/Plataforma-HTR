# Build a partir da raiz do repositório: docker build -f services/transcription/Dockerfile .
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

WORKDIR /app
# Versões fixadas e validadas (ver constraints.txt na raiz). A imagem usa o Python do sistema
# (Ubuntu 24.04), que bloqueia pip global (PEP 668): liberado por ser um container dedicado.
COPY constraints.txt /app/constraints.txt
ENV PIP_CONSTRAINT=/app/constraints.txt PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis]"
COPY services/transcription /app/services/transcription
RUN pip install --no-cache-dir /app/services/transcription

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
CMD ["python", "-m", "htr_transcription", "worker"]
