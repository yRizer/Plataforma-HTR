#!/bin/bash
set -e

cd "/workspaces/Transcrição HTR"

# Instala no Python do sistema do container (é o que o site usa via `docker exec ... python`).
echo "📦 Instalando os serviços em modo editável..."
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-dev.txt

# Caminho ASCII para o projeto (evita problemas com o 'ç' ao chamar de fora do container).
ln -sfn "/workspaces/Transcrição HTR" /tmp/ws

echo "✅ Ambiente pronto!"
python --version
