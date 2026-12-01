# Use uma imagem base oficial do PyTorch com CUDA 
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# Garantir pip atualizado com CUDA
RUN python -m pip install --upgrade pip setuptools wheel

# 1. Instalar dependências do sistema (Poppler para PDF e libs gráficas para OpenCV)
RUN apt-get update && apt-get install -y \
    poppler-utils \
    ffmpeg libsm6 libxext6 libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# 2. Configurar pasta de trabalho
WORKDIR /app

# 3. Copiar e instalar requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Comando para manter o container rodando (para você conectar o VS Code)
CMD ["tail", "-f", "/dev/null"]