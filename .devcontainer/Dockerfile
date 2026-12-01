# Ambiente de desenvolvimento (devcontainer) com GPU: roda todos os serviços e o treino.
# Mesma versão de torch/CUDA do container validado (ver constraints.txt).
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime

# Esta imagem usa o Python 3.12 do Ubuntu 24.04 (sem conda), que bloqueia `pip install` global
# (PEP 668). Num container dedicado isso é seguro de liberar; o torch já vem instalado nele.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore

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
