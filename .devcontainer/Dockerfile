# Ambiente de desenvolvimento (devcontainer) com GPU: roda todos os serviços e o treino.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

RUN python -m pip install --upgrade pip setuptools wheel

# Poppler para PDF e bibliotecas gráficas para o OpenCV
RUN apt-get update && apt-get install -y \
    poppler-utils \
    ffmpeg libsm6 libxext6 libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Os pacotes do projeto são instalados em modo editável pelo post-create.sh
# (pip install -r requirements-dev.txt), porque dependem do código montado em /workspaces.

# Mantém o container rodando para o VS Code conectar
CMD ["tail", "-f", "/dev/null"]
