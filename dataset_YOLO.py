import os
import shutil
import random
from lxml import etree
from pathlib import Path
from tqdm import tqdm

# --- CONFIGURAÇÕES ---
# Onde estão as pastas bagunçadas com XMLs e Imagens
INPUT_BASE_DIR = r"/workspaces/Transcrição HTR/Training Data/Datasets/Data" 

# Onde o dataset limpo e estruturado para o YOLO será criado
YOLO_BASE_DIR = r"/workspaces/Transcrição HTR/yolo_dataset"

PROPORCAO_TREINO = 0.9 # 90% para treino, 10% para validação

def setup_yolo_directories():
    """Cria a estrutura de pastas exigida pelo YOLO."""
    pastas = [
        os.path.join(YOLO_BASE_DIR, "images", "train"),
        os.path.join(YOLO_BASE_DIR, "images", "val"),
        os.path.join(YOLO_BASE_DIR, "labels", "train"),
        os.path.join(YOLO_BASE_DIR, "labels", "val")
    ]
    for p in pastas:
        os.makedirs(p, exist_ok=True)

def parse_and_normalize_xml(xml_path):
    """Lê o XML, extrai os polígonos e normaliza para o formato YOLO."""
    tree = etree.parse(xml_path)
    root = tree.getroot()
    ns = {'ns': root.nsmap[None]}
    
    page = root.find('.//ns:Page', ns)
    if page is None:
        return []
        
    img_width = float(page.get('imageWidth'))
    img_height = float(page.get('imageHeight'))
    
    linhas_yolo = []
    
    for text_line in root.findall('.//ns:TextLine', ns):
        coords = text_line.find('./ns:Coords', ns)
        if coords is not None:
            points_str = coords.get('points')
            lista_pontos_norm = []
            
            for p in points_str.split():
                if ',' not in p: continue
                x_str, y_str = p.split(',')
                
                # Normaliza: divide pela dimensão da imagem e garante limite entre 0 e 1
                x_norm = max(0.0, min(1.0, round(float(x_str) / img_width, 6)))
                y_norm = max(0.0, min(1.0, round(float(y_str) / img_height, 6)))
                
                lista_pontos_norm.extend([str(x_norm), str(y_norm)])
            
            if lista_pontos_norm:
                # Classe 0 representa a "linha_de_texto"
                linhas_yolo.append("0 " + " ".join(lista_pontos_norm))
                
    return linhas_yolo

def main():
    setup_yolo_directories()
    
    print("🔍 Mapeando arquivos XML...")
    xml_files = list(Path(INPUT_BASE_DIR).rglob("*.xml"))
    
    pares_validos = []
    
    print("⚙️ Verificando pares de Imagem/XML e extraindo polígonos...")
    for xml_file in tqdm(xml_files):
        # Lógica de busca da imagem (mesma do seu script de recorte)
        image_name = xml_file.stem + ".jpg" 
        possible_img_path = xml_file.parent.parent / image_name
        
        if not possible_img_path.exists():
             possible_img_path = xml_file.parent / image_name
             
        if not possible_img_path.exists():
            continue # Pula se não achar a imagem
            
        # Extrai as linhas normalizadas
        try:
            linhas_yolo = parse_and_normalize_xml(str(xml_file))
            if linhas_yolo:
                pares_validos.append({
                    'xml_name': xml_file.stem,
                    'img_path': str(possible_img_path),
                    'yolo_data': "\n".join(linhas_yolo) + "\n"
                })
        except Exception as e:
            pass # Ignora XMLs corrompidos
            
    # --- Sorteio e Separação ---
    print(f"\n🎲 Sorteando {len(pares_validos)} pares válidos...")
    random.seed(42) # Mantém a reprodutibilidade
    random.shuffle(pares_validos)
    
    corte = int(len(pares_validos) * PROPORCAO_TREINO)
    treino = pares_validos[:corte]
    validacao = pares_validos[corte:]
    
    # --- Cópia e Gravação Final ---
    def processar_lote(lote, subpasta):
        for item in tqdm(lote, desc=f"Copiando para {subpasta}"):
            img_origem = item['img_path']
            nome_arquivo = item['xml_name']
            
            # Caminhos de destino
            img_destino = os.path.join(YOLO_BASE_DIR, "images", subpasta, f"{nome_arquivo}.jpg")
            txt_destino = os.path.join(YOLO_BASE_DIR, "labels", subpasta, f"{nome_arquivo}.txt")
            
            # Copia a imagem e escreve o txt
            shutil.copy2(img_origem, img_destino)
            with open(txt_destino, 'w', encoding='utf-8') as f:
                f.write(item['yolo_data'])
                
        return len(lote)

    print("\n📦 Construindo dataset de Treino...")
    qtd_train = processar_lote(treino, "train")
    
    print("\n📦 Construindo dataset de Validação...")
    qtd_val = processar_lote(validacao, "val")
    
    print("\n🎉 ESTRUTURA FINALIZADA!")
    print(f"✅ Treino: {qtd_train} documentos.")
    print(f"✅ Validação: {qtd_val} documentos.")
    print(f"📁 Diretório pronto: {YOLO_BASE_DIR}")

if __name__ == "__main__":
    main()