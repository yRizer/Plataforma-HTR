from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw

IMAGEM_PATH = "/workspaces/Transcrição HTR/image.png"
IMAGEM_OUTPUT_PATH = "cache/layout_output.json"

offset = 10

def load_layout(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
layouts = load_layout(IMAGEM_OUTPUT_PATH)["bboxes"]

image = Image.open(IMAGEM_PATH)
image = image.convert("RGB")
draw = ImageDraw.Draw(image)

def apply_offset(polygon, offset):
    for index, point in enumerate(polygon):
        if index == 0:
            yield (point[0] - offset, point[1] - offset)  # Top-left
        elif index == 1:
            yield (point[0] + offset, point[1] - offset)  # Top-right
        else:
            yield (point[0], point[1])  # Bottom-right and Bottom-left

for layout in layouts:
    
    polygon = layout["polygon"]
    
    # Convertendo a lista de coordenadas para um formato adequado para o desenho
    polygon_coordinates = list(apply_offset(polygon, offset))
    
    print(f"Polygon coordinates: {polygon_coordinates}")
    # if "label" in layout:
    #     print(f"Label: {layout['label']}")
    print(f"Confidence: {layout['confidence']}")
    
    draw.polygon(polygon_coordinates, outline=(int(255 - 255 * layout['confidence']), int(255 * layout['confidence']), 0), width=2)



image.save("cache/Image.png")
# image.show()