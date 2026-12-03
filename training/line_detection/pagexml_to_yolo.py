"""Gera um dataset YOLO de segmentação de linhas a partir de PAGE-XML (Transkribus).

Exemplo:
    python training/line_detection/pagexml_to_yolo.py \
        --input  data/datasets/transcription/treino_inicial/Data \
        --output data/datasets/line_detection/pagexml
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from tqdm import tqdm

from htr_common.geometry import normalize_polygon
from htr_common.pagexml import find_image_for_xml, parse_page_xml


def to_yolo_lines(xml_path: Path) -> list[str]:
    page = parse_page_xml(xml_path)
    if not page.width or not page.height:
        return []
    lines = []
    for line in page.lines:
        coords = normalize_polygon(line.points.tolist(), page.width, page.height)
        lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))  # classe 0 = linha_de_texto
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Pasta com PAGE-XML + imagens (busca recursiva)")
    parser.add_argument("--output", type=Path, required=True, help="Raiz do dataset YOLO a criar")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = []
    for xml_file in tqdm(sorted(args.input.rglob("*.xml")), desc="Lendo PAGE-XML"):
        image = find_image_for_xml(xml_file)
        if image is None:
            continue
        try:
            lines = to_yolo_lines(xml_file)
        except Exception as exc:  # noqa: BLE001 - XML corrompido
            print(f"Ignorando {xml_file.name}: {exc}")
            continue
        if lines:
            pairs.append((xml_file.stem, image, lines))

    random.Random(args.seed).shuffle(pairs)
    cut = int(len(pairs) * args.train_ratio)
    splits = {"train": pairs[:cut], "val": pairs[cut:]}

    for split, items in splits.items():
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
        for stem, image, lines in tqdm(items, desc=f"Gravando {split}"):
            shutil.copy2(image, args.output / "images" / split / f"{stem}{image.suffix}")
            (args.output / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Treino: {len(splits['train'])} | Validação: {len(splits['val'])} -> {args.output}")


if __name__ == "__main__":
    main()
