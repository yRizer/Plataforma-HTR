import os
import cv2
import pandas as pd
import numpy as np
from lxml import etree
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURAÇÕES ---
# Onde você descompactou o ZIP do Zenodo
INPUT_BASE_DIR = r"/workspaces/Transcrição HTR/Training Data/Datasets/Data" 
# Onde vamos salvar os recortes prontos para o TrOCR
OUTPUT_DIR = r"/workspaces/Transcrição HTR/Training Data/Datasets/Output"
OUTPUT_IMAGES = os.path.join(OUTPUT_DIR, "images")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "labels.csv")

def parse_page_xml(xml_path):
    """Lê o XML do Transkribus e extrai polígonos e textos."""
    tree = etree.parse(xml_path)
    root = tree.getroot()
    ns = {'ns': root.nsmap[None]} # Namespace do XML
    
    lines = []
    # Itera sobre cada região de texto e linha
    for text_line in root.findall('.//ns:TextLine', ns):
        # 1. Pega o Texto (Ground Truth)
        text_equiv = text_line.find('./ns:TextEquiv/ns:Unicode', ns)
        if text_equiv is None or not text_equiv.text:
            continue
        
        texto = text_equiv.text
        
        # 2. Pega as Coordenadas (Polígono)
        coords = text_line.find('./ns:Coords', ns)
        points_str = coords.get('points')
        
        # Converte string "x1,y1 x2,y2..." para lista de pontos numpy
        points = []
        for p in points_str.split():
            x, y = map(int, p.split(','))
            points.append([x, y])
            
        lines.append({'text': texto, 'points': np.array(points, dtype=np.int32)})
        
    return lines

def crop_polygon(image, points):
    """
    Recorta a imagem seguindo exatamente os vértices do polígono.
    O que estiver fora do polígono vira fundo branco (255, 255, 255).
    """
    # 1. Pega o retângulo limite (Bounding Box) para recortar a área de interesse
    rect = cv2.boundingRect(points)
    x, y, w, h = rect
    
    # Recorte inicial retangular
    cropped = image[y:y+h, x:x+w].copy()
    
    # 2. Ajusta os pontos do polígono para o sistema de coordenadas do recorte
    # (Ex: se o ponto era [1050, 500] e o recorte começou em x=1000, o novo ponto é [50, ...])
    points = points - points.min(axis=0)
    
    # 3. Cria uma máscara preta do tamanho do recorte
    mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
    
    # Desenha o polígono branco preenchido na máscara
    cv2.drawContours(mask, [points], -1, (255, 255, 255), -1, cv2.LINE_AA)
    
    # 4. Aplica a máscara para deixar o fundo branco
    # Cria uma imagem puramente branca
    white_bg = np.ones_like(cropped, dtype=np.uint8) * 255
    
    # Copia a imagem original apenas onde a máscara é branca
    # (Usa bitwise_and para recortar a "tinta" e bitwise_not para pintar o fundo)
    mask_inv = cv2.bitwise_not(mask) # Inverte a máscara (o que é fundo vira branco)
    
    # Parte do Texto (Original)
    text_part = cv2.bitwise_and(cropped, cropped, mask=mask)
    
    # Parte do Fundo (Branco)
    bg_part = cv2.bitwise_and(white_bg, white_bg, mask=mask_inv)
    
    # Soma as duas partes
    final_image = cv2.add(text_part, bg_part)
    
    return final_image

def main():
    if not os.path.exists(OUTPUT_IMAGES):
        os.makedirs(OUTPUT_IMAGES)
    
    data_records = []
    
    # Encontra todos os arquivos XML recursivamente
    xml_files = list(Path(INPUT_BASE_DIR).rglob("*.xml"))
    
    print(f"Encontrados {len(xml_files)} arquivos XML. Processando...")
    
    count = 0
    for xml_file in tqdm(xml_files):
        # Tenta achar a imagem correspondente (geralmente mesmo nome, extensão .jpg)
        # A estrutura do Transkribus varia, às vezes a imagem está na pasta ../img/
        image_name = xml_file.stem + ".jpg" # Ou .png, verifique no dataset
        
        # Procura a imagem nas pastas vizinhas
        possible_img_path = xml_file.parent.parent / image_name
        if not possible_img_path.exists():
             # Tenta no mesmo diretório
             possible_img_path = xml_file.parent / image_name
        
        if not possible_img_path.exists():
            continue
        
        # Carrega Imagem
        img = cv2.imread(str(possible_img_path))
        if img is None: continue
        
        # Extrai linhas
        lines = parse_page_xml(str(xml_file))
        
        for i, line in enumerate(lines):
            try:
                # Recorta
                img_crop = crop_polygon(img, line['points'])
                
                # Salva
                output_filename = f"{xml_file.stem}_line_{i:03d}.jpg"
                cv2.imwrite(os.path.join(OUTPUT_IMAGES, output_filename), img_crop)
                
                # Registra no CSV
                data_records.append({
                    "file_name": output_filename,
                    "text": line['text']
                })
                count += 1
            except Exception as e:
                pass

    # Salva CSV Final
    df = pd.DataFrame(data_records)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nProcessamento concluído! {count} linhas extraídas para {OUTPUT_DIR}")

if __name__ == "__main__":
    main()