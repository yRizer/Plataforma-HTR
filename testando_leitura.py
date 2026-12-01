import os
import random
import pandas as pd
import torch
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

# --- CONFIGURAÇÕES DOS CAMINHOS ---
# Usando os mesmos caminhos do seu treinamento no Docker
MODEL_DIR = r"/workspaces/Transcrição HTR/models/"
DATA_DIR = r"/workspaces/Transcrição HTR/Training Data/Datasets/Output/images"
LABEL_FILE = r"/workspaces/Transcrição HTR/Training Data/Datasets/Output/labels.csv"
# ENCODER_ID = "google/vit-base-patch16-224"

print("--- 1. Carregando o Modelo Treinado ---")
# Carrega os pesos da sua placa de vídeo
model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR, use_safetensors=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# Tenta carregar as regras de imagem do seu modelo. Se não achar, puxa do Google.
feature_extractor = ViTImageProcessor.from_pretrained(MODEL_DIR)

# Joga para a RTX 3060 (se disponível) para ser instantâneo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval() # Modo de avaliação (desliga o aprendizado)

import torch.nn.functional as F

image_path = "/workspaces/Transcrição HTR/image.png" # Substitua pelo caminho da sua imagem
try:
    image = Image.open(image_path).convert("RGB")  
except Exception as e:
    print(f"❌ Erro ao abrir a imagem {image_path}: {e}")
    exit()

pixel_values = feature_extractor(image, return_tensors="pt").pixel_values.to(device)

with torch.no_grad():
    outputs = model.generate(
        pixel_values, 
        max_length=128,
        return_dict_in_generate=True,
        output_scores=True
    )

generated_ids = outputs.sequences[0]
scores = outputs.scores

generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
print(f"🤖 Previsão do Modelo : '{generated_text}'\n")

print("🔍 Confiança por Token (Partes de palavras):")
total_log_prob = 0.0
token_count = 0

for i in range(len(scores)):
    logits = scores[i]
    probs = F.softmax(logits, dim=-1)
    token_id = generated_ids[i+1]
    
    # Para se encontrar o token de fim de frase ou preenchimento
    if token_id == tokenizer.eos_token_id or token_id == tokenizer.pad_token_id:
        break
        
    token_prob = probs[0, token_id].item()
    
    # Decodifica apenas o token atual para melhor leitura
    clean_token = tokenizer.decode([token_id])
    # Representação visual de espaço, se houver
    visual_token = clean_token if clean_token.strip() else "[ESPAÇO]"
    
    print(f"   {visual_token:15} -> {token_prob:>7.2%}")
    total_log_prob += torch.log(torch.tensor(token_prob)).item()
    token_count += 1

if token_count > 0:
    # Média probabilística usando o log para evitar underflow
    avg_log_prob = total_log_prob / token_count
    frase_prob = torch.exp(torch.tensor(avg_log_prob)).item()
    print(f"\n📊 Confiança Média da Frase: {frase_prob:.2%}")
else:
    print("\n📊 Confiança Média da Frase: 0.00% (Vazio / Modelo não identificou letras)")
