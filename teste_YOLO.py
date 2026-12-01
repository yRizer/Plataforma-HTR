import cv2
import numpy as np
import os
import json
import math
from ultralytics import YOLO
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

BATCH_SIZE = 16

def ordenar_linhas_inteligente(linhas_filtradas, largura_imagem):
    """
    Usa a lógica de distância dos pontos médios (X) para descobrir 
    se é página simples ou página dupla/colunas.
    """
    if not linhas_filtradas:
        return []

    # 1. Pega os centros no eixo X de todas as linhas
    centros_x = [linha['x_esq'] + (linha['w'] / 2) for linha in linhas_filtradas]
    
    # 2. Divide as linhas fisicamente na metade da imagem
    metade_imagem = largura_imagem / 2
    linhas_esq = []
    linhas_dir = []
    
    for linha in linhas_filtradas:
        centro_x = linha['x_esq'] + (linha['w'] / 2)
        if centro_x < metade_imagem:
            linhas_esq.append(linha)
        else:
            linhas_dir.append(linha)

    # 3. Calcula a distância entre o "bolo" da esquerda e da direita
    is_pagina_dupla = False
    
    if len(linhas_esq) > 3 and len(linhas_dir) > 3:
        media_x_esq = np.mean([l['x_esq'] + (l['w']/2) for l in linhas_esq])
        media_x_dir = np.mean([l['x_esq'] + (l['w']/2) for l in linhas_dir])
        
        # Se a distância entre o centro da página esquerda e o centro da página direita
        # for maior que 30% da largura total da imagem, é quase certeza que são duas páginas.
        distancia_centros = media_x_dir - media_x_esq
        if distancia_centros > (largura_imagem * 0.30):
            is_pagina_dupla = True

    # 4. Faz a ordenação baseada na descoberta
    if is_pagina_dupla:
        # Ordena a página da esquerda de cima pra baixo
        linhas_esq_ordenadas = sorted(linhas_esq, key=lambda item: item['y_topo'])
        # Ordena a página da direita de cima pra baixo
        linhas_dir_ordenadas = sorted(linhas_dir, key=lambda item: item['y_topo'])
        
        linhas_finais = linhas_esq_ordenadas + linhas_dir_ordenadas
    else:
        # Ordena tudo de cima para baixo
        linhas_finais = sorted(linhas_filtradas, key=lambda item: item['y_topo'])
        
    return linhas_finais

def simplificar_poligono_dp(pontos, tolerancia_epsilon=0.005):
    """
    Aplica o algoritmo Douglas-Peucker para simplificar iterativamente os pontos do polígono.
    """
    pontos_float = pontos.astype(np.float32)
    perimetro = cv2.arcLength(pontos_float, True)
    epsilon = tolerancia_epsilon * perimetro
    pontos_simplificados = cv2.approxPolyDP(pontos_float, epsilon, True)
    # Retorna num formato nativo dício Python [ [x, y], [x, y] ]  para aceitação direta no JSON
    return pontos_simplificados.reshape(-1, 2).tolist()

if __name__ == "__main__":
    # Pastas de configuração
    PASTA_INPUT = "input_imagens"
    PASTA_OUTPUT = "resultado_final"
    
    # Cria as pastas se não existirem na máquina local
    os.makedirs(PASTA_INPUT, exist_ok=True)
    os.makedirs(PASTA_OUTPUT, exist_ok=True)
    
    # 1. Carrega o modelo especialista treinado (Usando path relativo como antes para total compatibilidade)
    caminho_modelo = r"runs/segment/extrator_linhas_v17/weights/best.pt"
    print(f"🔄 Carregando modelo YOLO de: {caminho_modelo}")
    model = YOLO(caminho_modelo)

    # 1.5 Carrega o modelo HTR
    MODEL_DIR_HTR = "models"
    try:
        print(f"🔄 Carregando modelo HTR de: {MODEL_DIR_HTR}")
        htr_model = VisionEncoderDecoderModel.from_pretrained(MODEL_DIR_HTR, use_safetensors=True)
        htr_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR_HTR)
        htr_processor = ViTImageProcessor.from_pretrained(MODEL_DIR_HTR)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        htr_model.to(device)
        htr_model.eval()
        use_htr = True
    except Exception as e:
        print(f"⚠️ Erro ao carregar modelo HTR: {e}")
        use_htr = False

    # 2. Varredura na pasta de entrada
    arquivos_entrada = [f for f in os.listdir(PASTA_INPUT) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not arquivos_entrada:
        print(f"⚠️ Nenhuma imagem encontrada na pasta '{PASTA_INPUT}'. Coloque suas imagens na pasta de Input e rode novamente.")
    
    for nome_imagem in arquivos_entrada:
        img_path = os.path.join(PASTA_INPUT, nome_imagem)
        nome_sem_extensao = os.path.splitext(nome_imagem)[0]
        
        # Cria a pasta de saída exclusiva para a imagem atual do loop
        pasta_saida_imagem = os.path.join(PASTA_OUTPUT, nome_sem_extensao)
        os.makedirs(pasta_saida_imagem, exist_ok=True)
        
        print(f"\n🔍 Processando imagem '{nome_imagem}'...")
        imagem_original = cv2.imread(img_path)
        if imagem_original is None:
            print(f"❌ Erro ao ler a imagem {img_path}. Pulando...")
            continue
            
        largura_imagem = imagem_original.shape[1]
        
        # Extração
        resultados = model.predict(img_path, conf=0.3, iou=0.43, retina_masks=True, end2end=False) 
        resultado = resultados[0]

        # Salva uma imagem com a marcação visual desenhada por cima (Bônus)
        caminho_visual = os.path.join(pasta_saida_imagem, "resultado_visual_poligonos.jpg")
        resultado.save(caminho_visual,
                        labels=False,
                        conf=False,
                        boxes=False
                    )

        # 3. Avalia os resultados da imagem processada
        if resultado.masks is not None:
            poligonos = resultado.masks.xy
            todas_as_linhas = []
            
            for i, poligono in enumerate(poligonos):
                pontos = np.array(poligono, dtype=np.int32)
                
                # A) Aplicando Douglas-Peucker (Tolerância default de 0.5% reflete o esqueleto das coordenadas)
                pontos_dp_lista = simplificar_poligono_dp(pontos, tolerancia_epsilon=0.005)
                
                # B) Recorte Físico 
                x, y, w, h = cv2.boundingRect(pontos)
                
                # Cria a máscara e recorta o fundo 
                mascara = np.zeros(imagem_original.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mascara, [pontos], 255)
                texto_recortado = cv2.bitwise_and(imagem_original, imagem_original, mask=mascara)
                
                # Pinta o fundo extirpado de branco visível 
                fundo_branco = np.ones_like(imagem_original) * 255
                fundo_branco[mascara == 255] = texto_recortado[mascara == 255]
                linha_final = fundo_branco[y:y+h, x:x+w]
                
                # C) Indexação
                todas_as_linhas.append({
                    'x_esq': x,
                    'y_topo': y,
                    'w': w,
                    'h': h,
                    'imagem': linha_final,
                    'id_original': i,
                    'coordenadas_globais_dp': pontos_dp_lista
                })
                
            # Ordena as linhas de acordo com a sua função layout "Página S" vs "Página D"
            linhas_ordenadas = ordenar_linhas_inteligente(todas_as_linhas, largura_imagem)
            
            # 4. Salva a rodada em arquivos
            dados_json = {}
            imagens_pil_para_batch = []
            
            # Etapa A: Preparação
            for i, linha in enumerate(linhas_ordenadas):
                id_linha = f"linha_recortada_{i+1:03d}"
                nome_saida_img = os.path.join(pasta_saida_imagem, f"{id_linha}.png")
                
                # Despejando crop em formato PNG (Lossless)
                cv2.imwrite(nome_saida_img, linha['imagem'])
                
                # Inicializa dicionário vazio para essa linha
                dados_json[id_linha] = {
                    "coordenadas_globais_dp": linha['coordenadas_globais_dp'],
                    "texto_previsto": "",
                    "confianca_frase": 0.0,
                    "detalhes_tokens": []
                }
                
                if use_htr:
                    img_rgb = cv2.cvtColor(linha['imagem'], cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(img_rgb)
                    imagens_pil_para_batch.append((id_linha, pil_img))
                    
            # Etapa B: Processamento em Lote (Batching) na GPU
            if use_htr and len(imagens_pil_para_batch) > 0:
                # Opcional: imprimir progresso se houver muitas linhas
                # print(f"Processando {len(imagens_pil_para_batch)} linhas em lotes de {BATCH_SIZE}...")
                
                for batch_start in range(0, len(imagens_pil_para_batch), BATCH_SIZE):
                    batch_chunk = imagens_pil_para_batch[batch_start:batch_start + BATCH_SIZE]
                    batch_ids = [item[0] for item in batch_chunk]
                    batch_imgs = [item[1] for item in batch_chunk]
                    
                    try:
                        pixel_values = htr_processor(images=batch_imgs, return_tensors="pt").pixel_values.to(device)
                        
                        with torch.no_grad():
                            outputs = htr_model.generate(
                                pixel_values, 
                                max_length=128,
                                return_dict_in_generate=True,
                                output_scores=True
                            )
                            
                        # Extrai as previsões de todos os itens do lote
                        for b_idx in range(len(batch_imgs)):
                            id_linha = batch_ids[b_idx]
                            generated_ids = outputs.sequences[b_idx]
                            texto_gerado = htr_tokenizer.decode(generated_ids, skip_special_tokens=True)
                            
                            total_log_prob = 0.0
                            token_count = 0
                            detalhes_tokens = []
                            
                            # Calcula probabilidade token a token
                            for idx_score in range(len(outputs.scores)):
                                logits = outputs.scores[idx_score][b_idx]
                                probs = F.softmax(logits, dim=-1)
                                token_id = generated_ids[idx_score+1]
                                
                                if token_id == htr_tokenizer.eos_token_id or token_id == htr_tokenizer.pad_token_id:
                                    break
                                    
                                token_prob = probs[token_id].item()
                                clean_token = htr_tokenizer.decode([token_id], skip_special_tokens=True)
                                
                                if not clean_token:
                                    continue
                                    
                                detalhes_tokens.append({
                                    "token": clean_token,
                                    "prob": token_prob
                                })
                                
                                total_log_prob += torch.log(torch.tensor(token_prob)).item()
                                token_count += 1
                                
                            confianca_frase = 0.0
                            if token_count > 0:
                                avg_log_prob = total_log_prob / token_count
                                confianca_frase = torch.exp(torch.tensor(avg_log_prob)).item()
                                
                            # Alimenta o JSON com os dados calculados deste lote
                            dados_json[id_linha]["texto_previsto"] = texto_gerado
                            dados_json[id_linha]["confianca_frase"] = confianca_frase
                            dados_json[id_linha]["detalhes_tokens"] = detalhes_tokens
                            
                    except Exception as e:
                        print(f"⚠️ Erro ao ler lote HTR (IDs: {batch_ids[0]} ao {batch_ids[-1]}): {e}")

            # 5. Produz JSON estruturado e bem legível (indentado por 4 spaces)
            caminho_json = os.path.join(pasta_saida_imagem, "coordenadas.json")
            with open(caminho_json, "w", encoding='utf-8') as f:
                json.dump(dados_json, f, indent=4, ensure_ascii=False)
                
            print(f"✅ Sucesso! {len(linhas_ordenadas)} linhas processadas de '{nome_imagem}'.")
            print(f"📂 Arquivos extraídos e JSON salvo em: {pasta_saida_imagem}")
        else:
            print(f"⚠️ Nenhuma linha detectada em '{nome_imagem}'.")

    print(f"\n🎉 Todos os documentos na fila finalizados!")