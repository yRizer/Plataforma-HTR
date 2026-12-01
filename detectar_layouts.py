import os
import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from tqdm import tqdm

# --- IMPORTS DO SURYA (API NOVA) ---
# from surya.detection import DetectionPredictor
# from surya.layout import LayoutPredictor, FoundationPredictor
from surya.settings import settings

# --- CONFIGURAÇÕES ---
INPUT_FOLDER = r"Images"  # Pasta de entrada (saída do processamento anterior)
OUTPUT_FOLDER = r"resultados_visualizacao_layout" # Pasta nova para ver os desenhos
BATCH_SIZE = 8  # <--- O SEGREDO DA VELOCIDADE NA GPU
# Na RTX 3060 (12GB), tente 4 ou 6. Se der erro de memória, baixe para 2.
# Na H200, você poderá usar 32 ou 64.

DPI = 560

settings.TORCH_DEVICE = "cuda"

def mapear_tarefas(pasta_entrada):
    """
    Escaneia os PDFs e cria uma lista de todas as páginas individuais a serem processadas
    """
    tarefas = []
    arquivos = [f for f in os.listdir(pasta_entrada) if f.lower().endswith('.pdf')]
    
    total_pdfs = 0
    total_paginas = 0
    
    for arquivo in arquivos:
        caminho = os.path.join(pasta_entrada, arquivo)
        
        try:
            doc = fitz.open(caminho)
            num_paginas = len(doc)
            total_pdfs += 1
            total_paginas += num_paginas
            
            for i in range(num_paginas):
                # (caminho_pdf, indice_pagina, output, dpi)
                tarefas.append((caminho, i, OUTPUT_FOLDER, DPI))
                
            doc.close()
            
        except Exception as e:
            print(f"Não foi possível ler {arquivo}: {e}")
            continue
    
    return tarefas
            
def processar_pagina(tarefas):
    for dados_tarefa in tarefas:
        caminho_pdf, num_pagina, pasta_saida, dpi_alvo = dados_tarefa
    
        nome_arquivo = os.path.basename(caminho_pdf)
        nome_base = os.path.splitext(nome_arquivo)[0]

        try:
            # Abre o PDF (Leve e rápido)
            doc = fitz.open(caminho_pdf)
            pagina = doc.load_page(num_pagina) # Carrega só a página necessária

            # Renderiza
            zoom = dpi_alvo / 72
            mat = fitz.Matrix(zoom, zoom)
            pix = pagina.get_pixmap(matrix=mat, alpha=False)

            nome_arquivo_final = f"{nome_base}_pag_{num_pagina+1:03d}.jpg"
            diretorio_saida = os.path.join(pasta_saida, nome_arquivo_final)
            print(f"Salvando {diretorio_saida}")

            pix.save(diretorio_saida)

            doc.close()

        except Exception as e:
            return False, f"Erro em {nome_arquivo} (Pág {num_pagina+1}): {str(e)}"

def main():
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        
    if not os.path.exists(INPUT_FOLDER):
        print("Pasta de entrada não encontrada.")
        return
    
    print("Passo inicial, excanear os pdfs")
    
    tarefas = mapear_tarefas(INPUT_FOLDER)
    
    processar_pagina(tarefas)

if __name__ == "__main__":
    main()
    
    # def desenhar_layout_na_imagem(pil_image, layout_result):
#     """
#     Recebe a imagem original e o resultado do Surya.
#     Desenha os polígonos e labels.
#     """
#     # Converter PIL (RGB) para OpenCV (BGR)
#     img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
#     # Cores para cada tipo de layout (BGR)
#     cores = {
#         'Text': (0, 255, 0),      # Verde
#         'Title': (0, 0, 255),     # Vermelho
#         'List': (255, 0, 0),      # Azul
#         'Table': (255, 0, 255),   # Roxo
#         'Figure': (0, 255, 255),  # Amarelo
#         'Header': (128, 128, 128),# Cinza
#         'Footer': (128, 128, 128)
#     }
#     cor_padrao = (200, 200, 200)

#     for box in layout_result.bboxes:
#         label = box.label
#         polygon = box.polygon # Lista de listas [[x,y], [x,y]...]
        
#         # Converte para formato que o OpenCV entende (array de int32)
#         pts = np.array(polygon, np.int32)
#         pts = pts.reshape((-1, 1, 2))
        
#         cor = cores.get(label, cor_padrao)
        
#         # 1. Desenhar o Polígono (Caixa)
#         cv2.polylines(img_cv, [pts], isClosed=True, color=cor, thickness=2)
        
#         # 2. Desenhar o Label (Texto)
#         # Pega o ponto mais alto para escrever o texto
#         x_text = int(polygon[0][0])
#         y_text = int(polygon[0][1]) - 10
        
#         texto_label = f"{label}"
#         cv2.putText(img_cv, texto_label, (x_text, y_text), 
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

#     return img_cv

# def main():
#     if not os.path.exists(OUTPUT_FOLDER):
#         os.makedirs(OUTPUT_FOLDER)

#     print("--- Inicializando Modelos na GPU (Isso demora um pouco) ---")
#     # Carregamos APENAS UMA VEZ.
#     foundation_predictor = FoundationPredictor()
#     # DetectionPredictor não é estritamente necessário só para layout, 
#     # mas o Surya usa internamente para refinar linhas.
#     det_predictor = DetectionPredictor() 
#     layout_predictor = LayoutPredictor(foundation_predictor)
#     print("Modelos carregados!")

#     # Listar todas as imagens
#     imagens_paths = [os.path.join(INPUT_FOLDER, f) for f in os.listdir(INPUT_FOLDER) if f.endswith('.png')]
#     total_imagens = len(imagens_paths)
    
#     if total_imagens == 0:
#         print("Nenhuma imagem encontrada.")
#         return

#     # --- PROCESSAMENTO EM BATCH (LOTE) ---
#     # Processamos de N em N imagens para usar o paralelismo da GPU
#     for i in tqdm(range(0, total_imagens, BATCH_SIZE), desc="Processando Lotes"):
        
#         # 1. Preparar o Lote
#         lote_paths = imagens_paths[i : i + BATCH_SIZE]
#         lote_imagens_pil = []
#         lote_nomes = []

#         # Carrega as imagens do disco para RAM
#         for caminho in lote_paths:
#             img = Image.open(caminho).convert("RGB")
#             lote_imagens_pil.append(img)
#             lote_nomes.append(os.path.basename(caminho))

#         # 2. Inferência na GPU (A Mágica acontece aqui)
#         # O Surya aceita uma LISTA de imagens. Ele processa todas juntas.
#         # Isso é muito mais rápido que fazer um loop 'for' simples.
#         try:
#             batch_predictions = layout_predictor(lote_imagens_pil)
#         except RuntimeError as e:
#             if "out of memory" in str(e).lower():
#                 print(f"\nERRO: GPU sem memória. Reduza o BATCH_SIZE (atual: {BATCH_SIZE}).")
#                 return
#             raise e

#         # 3. Desenhar e Salvar os resultados
#         for idx, resultado in enumerate(batch_predictions):
#             img_original = lote_imagens_pil[idx]
#             nome_arquivo = lote_nomes[idx]
            
#             # Desenha os retângulos
#             img_final_cv = desenhar_layout_na_imagem(img_original, resultado)
            
#             # Salva
#             caminho_saida = os.path.join(OUTPUT_FOLDER, "layout_" + nome_arquivo)
#             cv2.imwrite(caminho_saida, img_final_cv)

#     print(f"\nConcluído! Verifique a pasta: {OUTPUT_FOLDER}")