import json
import os
import cv2
import shutil
import random
from pathlib import Path

# === 1. CONFIGURAÇÕES DOS CAMINHOS ===
ARQUIVOS_JSON = "/workspaces/Transcrição HTR/yolo_dataset/VGG Dataset V2/json" # Onde estão os arquivos JSON exportados do VIA
PASTA_IMAGENS = "/workspaces/Transcrição HTR/yolo_dataset/VGG Dataset V2/images" # Onde as imagens originais (.png, .jpg) estão salvas
PASTA_SAIDA_TXT = "/workspaces/Transcrição HTR/yolo_dataset/VGG Dataset V2/labels" # Onde os arquivos .txt do YOLO serão salvos
YOLO_BASE_DIR = "/workspaces/Transcrição HTR/yolo_dataset/VGG Dataset V2" # Nova pasta raiz para não misturar com o dataset antigo
PROPORCAO_TREINO = 0.9 # 90% treino, 10% validação

def criar_pastas_yolo():
    pastas = [
        os.path.join(YOLO_BASE_DIR, "images", "train"),
        os.path.join(YOLO_BASE_DIR, "images", "val"),
        os.path.join(YOLO_BASE_DIR, "labels", "train"),
        os.path.join(YOLO_BASE_DIR, "labels", "val")
    ]
    for p in pastas:
        os.makedirs(p, exist_ok=True)

def processar_e_salvar(lote, subpasta):
    arquivos_salvos = 0
    for info_imagem in lote:
        nome_arquivo = info_imagem.get("filename")
        caminho_img_origem = os.path.join(PASTA_IMAGENS, nome_arquivo)
        
        # Carrega a imagem para pegar Largura e Altura
        img = cv2.imread(caminho_img_origem)
        if img is None:
            continue
            
        img_height, img_width = img.shape[:2]
        linhas_yolo = []
        regioes = info_imagem.get("regions", {})
        lista_regioes = regioes.values() if isinstance(regioes, dict) else regioes

        # Converte cada polígono
        for regiao in lista_regioes:
            shape = regiao.get("shape_attributes", {})
            if shape.get("name") != "polygon":
                continue
                
            pontos_x = shape.get("all_points_x", [])
            pontos_y = shape.get("all_points_y", [])
            
            if not pontos_x or not pontos_y:
                continue

            lista_coordenadas_yolo = []
            
            # Normaliza para porcentagem (0.0 a 1.0)
            for x, y in zip(pontos_x, pontos_y):
                x_norm = max(0.0, min(1.0, x / img_width))
                y_norm = max(0.0, min(1.0, y / img_height))
                lista_coordenadas_yolo.extend([f"{x_norm:.6f}", f"{y_norm:.6f}"])
            
            if lista_coordenadas_yolo:
                linhas_yolo.append("0 " + " ".join(lista_coordenadas_yolo))

        # Se encontrou linhas, salva o TXT e copia a Imagem
        if linhas_yolo:
            nome_base = os.path.splitext(nome_arquivo)[0]
            
            # Define os caminhos de destino
            txt_destino = os.path.join(YOLO_BASE_DIR, "labels", subpasta, f"{nome_base}.txt")
            img_destino = os.path.join(YOLO_BASE_DIR, "images", subpasta, nome_arquivo)
            
            # Grava o .txt
            with open(txt_destino, "w", encoding="utf-8") as f_txt:
                f_txt.write("\n".join(linhas_yolo) + "\n")
            
            # Copia a imagem
            shutil.copy2(caminho_img_origem, img_destino)
            arquivos_salvos += 1
            
    return arquivos_salvos

def main():
    print(f"🔄 Lendo anotações do arquivo: {ARQUIVOS_JSON}")
    criar_pastas_yolo()
    
    json_files = list(Path(ARQUIVOS_JSON).rglob("*.json"))
    
    for json_file in json_files:
    
        with open(json_file, 'r', encoding='utf-8') as f:
            dados_via = json.load(f)

        # Coleta todas as imagens válidas que estão no JSON e na pasta
        imagens_validas = []
        for chave, info_imagem in dados_via.items():
            nome_arquivo = info_imagem.get("filename")
            if nome_arquivo and os.path.exists(os.path.join(PASTA_IMAGENS, nome_arquivo)):
                imagens_validas.append(info_imagem)

        if not imagens_validas:
            print("❌ Nenhuma imagem válida encontrada. Verifique os caminhos.")
            return

        # Sorteio para separar Train e Val
        print(f"🎲 Sorteando {len(imagens_validas)} imagens válidas...")
        random.seed(42) # Garante que o sorteio seja sempre o mesmo
        random.shuffle(imagens_validas)

        corte = max(1, int(len(imagens_validas) * PROPORCAO_TREINO)) # Garante pelo menos 1 no treino

        # Se você tiver muito poucas imagens (ex: 1), força ela pro treino e deixa val vazio
        if len(imagens_validas) == 1:
            treino = imagens_validas
            validacao = []
        else:
            treino = imagens_validas[:corte]
            validacao = imagens_validas[corte:]

        print("\n📦 Construindo dataset de Treino...")
        qtd_train = processar_e_salvar(treino, "train")

        print("📦 Construindo dataset de Validação...")
        qtd_val = processar_e_salvar(validacao, "val")
    
    print("\n🎉 ESTRUTURA FINALIZADA!")
    print(f"✅ Treino: {qtd_train} imagens preparadas.")
    print(f"✅ Validação: {qtd_val} imagens preparadas.")
    print(f"📁 Tudo salvo na pasta: {YOLO_BASE_DIR}")

if __name__ == "__main__":
    main()