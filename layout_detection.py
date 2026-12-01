import json
import os

from PIL import Image
from surya.settings import settings
from pathlib import Path

IMAGE_PATH = "/workspaces/Transcrição HTR/image.png"
LAYOUT_BATCH_SIZE = 32
DETECTOR_BATCH_SIZE = 32
RECOGNITION_BATCH_SIZE = 32

settings.TORCH_DEVICE = "cuda"

def serialize_polygon(polygon):
    """Converte lista de pontos [[x,y],...] para lista de floats serializável."""
    if not polygon:
        return []
    return [[float(coord) for coord in point] for point in polygon]

def serialize_bbox(bbox):
    """Garante que a bbox seja uma lista de floats."""
    if not bbox:
        return []
    return [float(x) for x in bbox]

def ocr_result_to_dict(ocr_result):
    """
    Converte um objeto OCRResult do Surya para um dicionário Python.
    Captura Linhas -> Palavras -> Caracteres.
    """
    output = {
        "image_bbox": serialize_bbox(ocr_result.image_bbox),
        "text_lines": []
    }

    # Itera sobre as linhas de texto detectadas
    for line in ocr_result.text_lines:
        line_data = {
            "text": line.text,
            "confidence": float(line.confidence),
            "bbox": serialize_bbox(line.bbox),
            "polygon": serialize_polygon(line.polygon),
            "words": [], # Vamos salvar as palavras também
            # "chars": [] # Descomente se quiser salvar cada letra (arquivo fica grande)
        }

        # Serializa as palavras (TextWord) se existirem
        if hasattr(line, 'words') and line.words:
            for word in line.words:
                word_data = {
                    "text": word.text,
                    "confidence": float(word.confidence),
                    "bbox": serialize_bbox(word.bbox),
                    "polygon": serialize_polygon(word.polygon)
                }
                line_data["words"].append(word_data)

        # Serializa os caracteres (TextChar) se existirem (Opcional, pois gera muito dado)
        # Se você precisar da posição exata de cada letra, descomente abaixo:
        """
        if hasattr(line, 'chars') and line.chars:
            for char in line.chars:
                char_data = {
                    "text": char.text,
                    "confidence": float(char.confidence),
                    "bbox": serialize_bbox(char.bbox),
                    "polygon": serialize_polygon(char.polygon)
                }
                line_data["chars"].append(char_data)
        """
        
        output["text_lines"].append(line_data)

    return output

def save_ocr_results(results_list, output_path):
    """
    Salva uma LISTA de resultados (batch) ou um único resultado em JSON.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # O Surya retorna uma lista (um resultado por imagem). 
    # Vamos preparar dados para salvar tudo.
    data_to_save = []
    
    # Verifica se é uma lista ou um único objeto
    if isinstance(results_list, list):
        for res in results_list:
            data_to_save.append(ocr_result_to_dict(res))
    else:
        # Caso seja passado apenas um objeto OCRResult solto
        data_to_save.append(ocr_result_to_dict(results_list))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=2)
    
    print(f"JSON salvo com sucesso em: {path}")

def layout_result_to_dict(lr):
    return {
        "bboxes": [
            {
                "polygon": box.polygon,
                "confidence": float(box.confidence),
                "label": box.label,
                "position": box.position,
                "top_k": {k: float(v) for k, v in box.top_k.items()},
                "bbox": [float(x) for x in box.bbox],
            }
            for box in lr.bboxes
        ],
        "image_bbox": [float(x) for x in lr.image_bbox],
        "sliced": bool(lr.sliced),
    }
    
def line_detection_result_to_dict(ld):
    return {
        "bboxes": [
            {
                "polygon": box.polygon,
                "confidence": float(box.confidence),
                "bbox": [float(x) for x in box.bbox],
            }
            for box in ld.bboxes
        ],
        "image_bbox": [float(x) for x in ld.image_bbox],
        "heatmap": ld.heatmap.tolist() if ld.heatmap is not None else None,
        "affinity_map": ld.affinity_map.tolist() if ld.affinity_map is not None else None,
    }

def save_layout(lr, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(layout_result_to_dict(lr), f, ensure_ascii=False, indent=2)

def save_line_detection(ld, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(line_detection_result_to_dict(ld), f, ensure_ascii=False, indent=2)
        
def load_layout(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
def layout_detection():
    from surya.foundation import FoundationPredictor
    from surya.layout import LayoutPredictor
    
    image = Image.open(IMAGE_PATH)

    # layout_predictions is a list of dicts, one per image
    layout_predictor = LayoutPredictor(FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT))
    layout_detections = layout_predictor([image], batch_size=LAYOUT_BATCH_SIZE)
    
    print(layout_detections)

    save_layout(layout_detections[0], "cache/layout_output.json")


def text_line_detection():
    from surya.detection import DetectionPredictor
    
    image = Image.open(IMAGE_PATH)
    detection_predictor = DetectionPredictor()
    
    predictions = detection_predictor([image], batch_size=DETECTOR_BATCH_SIZE)
    save_line_detection(predictions[0], "cache/line_detection_output.json")
    
    print(predictions)
    
def surya_ocr():
    from surya.foundation import FoundationPredictor
    from surya.detection import DetectionPredictor
    from surya.recognition import RecognitionPredictor
    
    image = Image.open(IMAGE_PATH)
    
    foundation_predictor = FoundationPredictor()
    recognition_predictor = RecognitionPredictor(foundation_predictor)
    detection_predictor = DetectionPredictor()

    predictions = recognition_predictor([image], det_predictor=detection_predictor, recognition_batch_size=RECOGNITION_BATCH_SIZE, return_words=True)
    
    save_ocr_results(predictions[0], "cache/ocr_output.json")
    print(predictions)
    

if __name__ == "__main__":
    layout_detection()
    # text_line_detection()
    # surya_ocr()