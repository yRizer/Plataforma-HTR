# Build a partir da raiz do repositório: docker build -f services/line_detection/Dockerfile .
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Versões fixadas e validadas (ver constraints.txt na raiz). A imagem usa o Python do sistema
# (Ubuntu 24.04), que bloqueia pip global (PEP 668): liberado por ser um container dedicado.
COPY constraints.txt /app/constraints.txt
ENV PIP_CONSTRAINT=/app/constraints.txt PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
COPY libs/htr_common /app/libs/htr_common
RUN pip install --no-cache-dir "/app/libs/htr_common[redis]"
COPY services/line_detection /app/services/line_detection
RUN pip install --no-cache-dir /app/services/line_detection

ENV HTR_ROOT=/app HTR_DATA_DIR=/data PYTHONUNBUFFERED=1
CMD ["python", "-m", "htr_line_detection", "worker"]
