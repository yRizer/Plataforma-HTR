import os
import fitz  # PyMuPDF
import cv2   # OpenCV
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# --- CONFIGURAÇÕES ---
INPUT_FOLDER = r"Images"
OUTPUT_FOLDER = r"resultados_otimizados"
DPI = 560

# Parâmetros de Processamento (Sauvola ou Gaussian)
# Mantendo o Gaussian + CLAHE que você preferiu
CLAHE_CLIP_LIMIT = 1.5
CLAHE_GRID_SIZE = (4, 4)
BLOCK_SIZE = 9
C_CONSTANT = 5
AREA_MINIMA_RUADO = 20
# ---------------------

def remover_ruido_por_area(img_binaria_fundo_branco, area_minima):
    # (Função idêntica à anterior - mantida para integridade)
    img_inv = cv2.bitwise_not(img_binaria_fundo_branco)
    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(img_inv, connectivity=8)
    mask_limpa = np.zeros_like(img_inv)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= area_minima:
            mask_limpa[labels_im == i] = 255
    return cv2.bitwise_not(mask_limpa)

def processar_uma_pagina(dados_tarefa):
    """
    Worker que processa APENAS UMA página específica de um PDF.
    Recebe: (caminho_pdf, numero_pagina, pasta_saida, dpi)
    """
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
        
        # --- LÓGICA DE IMAGEM ---
        if pixmap_n := pix.n < 3:
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            gray = img_np if pix.n == 1 else cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
            if pix.n != 1: gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        else:
            img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            gray = cv2.cvtColor(cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)

        # CLAHE
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_GRID_SIZE)
        gray_norm = clahe.apply(gray)

        # Binarização
        binaria = cv2.adaptiveThreshold(
            gray_norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK_SIZE, C_CONSTANT
        )
        
        # Remoção de Ruído Leve
        binaria = cv2.medianBlur(binaria, 3)

        # Limpeza de Área
        img_final = remover_ruido_por_area(binaria, AREA_MINIMA_RUADO)
        # ------------------------

        # Salva
        nome_saida = f"{nome_base}_pag_{num_pagina+1:03d}.png"
        caminho_saida = os.path.join(pasta_saida, nome_saida)
        cv2.imwrite(caminho_saida, img_final)
        
        doc.close()
        return True, None

    except Exception as e:
        return False, f"Erro em {nome_arquivo} (Pág {num_pagina+1}): {str(e)}"

def mapear_tarefas(pasta_entrada):
    """
    Escaneia os PDFs e cria uma lista de todas as páginas individuais a serem processadas.
    """
    tarefas = []
    arquivos = [f for f in os.listdir(pasta_entrada) if f.lower().endswith('.pdf')]
    
    print("Mapeando páginas dentro dos PDFs (Isso é rápido)...")
    total_pdfs = 0
    total_paginas = 0
    
    for arquivo in arquivos:
        caminho = os.path.join(pasta_entrada, arquivo)
        try:
            doc = fitz.open(caminho)
            num_paginas = len(doc)
            total_pdfs += 1
            total_paginas += num_paginas
            
            # Cria uma tarefa para cada página deste PDF
            for i in range(num_paginas):
                # (caminho_pdf, indice_pagina, output, dpi)
                tarefas.append((caminho, i, OUTPUT_FOLDER, DPI))
            
            doc.close()
        except Exception as e:
            print(f"Não foi possível ler {arquivo}: {e}")
            
    print(f"Mapeamento concluído: {total_pdfs} PDFs contendo {total_paginas} páginas no total.")
    return tarefas

def main():
    if not os.path.exists(INPUT_FOLDER):
        print("Pasta de entrada não encontrada.")
        return
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # 1. Fase de Planejamento: Descobrir o trabalho total
    lista_de_todas_as_paginas = mapear_tarefas(INPUT_FOLDER)
    
    if not lista_de_todas_as_paginas:
        print("Nenhuma página encontrada.")
        return

    # 2. Fase de Execução: Paralelismo Massivo
    # max_workers=None usa automaticamente o número de núcleos da CPU (ex: 12)
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(processar_uma_pagina, t) for t in lista_de_todas_as_paginas]
        
        erros = []
        for future in tqdm(as_completed(futures), total=len(lista_de_todas_as_paginas), desc="Processando Páginas"):
            sucesso, msg = future.result()
            if not sucesso:
                erros.append(msg)

    print("\nProcessamento Concluído.")
    if erros:
        print(f"{len(erros)} erros encontrados:")
        for erro in erros:
            print(erro)
    else:
        print("Sucesso total! Verifique a pasta de saída.")

if __name__ == "__main__":
    main()