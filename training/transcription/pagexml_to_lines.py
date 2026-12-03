"""Gera um dataset de linhas (recorte + texto) a partir de PAGE-XML (Transkribus).

Saída no mesmo formato que o site exporta: <output>/images/*.jpg + <output>/labels.csv (file_name,text).
O recorte usa a mesma função do pipeline (htr_common.geometry.crop_polygon),
para que treino e inferência vejam recortes iguais.

Exemplo:
    python training/transcription/pagexml_to_lines.py \
        --input  data/datasets/transcription/treino_inicial/Data \
        --output data/datasets/transcription/treino_inicial/Output
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
from tqdm import tqdm

from htr_common.geometry import crop_polygon
from htr_common.pagexml import find_image_for_xml, parse_page_xml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    images_out = args.output / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    records = []
    for xml_file in tqdm(sorted(args.input.rglob("*.xml")), desc="Recortando linhas"):
        image_path = find_image_for_xml(xml_file)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        for i, line in enumerate(parse_page_xml(xml_file).lines):
            if not line.text:
                continue
            name = f"{xml_file.stem}_line_{i:03d}.jpg"
            try:
                cv2.imwrite(str(images_out / name), crop_polygon(image, line.points))
            except cv2.error as exc:
                print(f"Ignorando {name}: {exc}")
                continue
            records.append((name, line.text))

    with open(args.output / "labels.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "text"])
        writer.writerows(records)

    print(f"{len(records)} linhas extraídas para {args.output}")


if __name__ == "__main__":
    main()
