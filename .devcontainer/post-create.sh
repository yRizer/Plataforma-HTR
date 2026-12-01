#!/bin/bash
set -e

echo "🐳 Criando ambiente virtual..."
cd /workspaces/Transcrição\ HTR
python -m venv .venv

echo "📦 Instalando dependências..."
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install -q -r requirements.txt

echo "✅ Ambiente pronto!"
.venv/bin/python --version