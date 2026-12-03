"""Gera um dataset YOLO a partir de anotações do VGG Image Annotator (VIA, JSON).

Estrutura esperada em --dataset:
    json/      arquivos .json exportados do VIA (busca recursiva)
    images/    imagens originais referenciadas pelo campo 'filename'

Saída (na mesma pasta): images/{train,val} e labels/{train,val}.

Exemplo:
    python training/line_detection/via_to_yolo.py --dataset data/datasets/line_detection/vgg_v2
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2

from htr_common.geometry import normalize_polygon


def via_regions_to_yolo(info: dict, width: int, height: int) -> list[str]:
    regions = info.get("regions", {})
    regions = regions.values() if isinstance(regions, dict) else regions
    lines = []
    for region in regions:
        shape = region.get("shape_attributes", {})
        if shape.get("name") != "polygon":
            continue
        xs, ys = shape.get("all_points_x", []), shape.get("all_points_y", [])
        if len(xs) < 3 or len(xs) != len(ys):
            continue
        coords = normalize_polygon(list(zip(xs, ys)), width, height)
        lines.append("0 " + " ".join(f"{c:.6f}" for c in coords))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--json-dir", type=Path, default=None, help="Padrão: <dataset>/json")
    parser.add_argument("--images-dir", type=Path, default=None, help="Padrão: <dataset>/images")
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    json_dir = args.json_dir or args.dataset / "json"
    images_dir = args.images_dir or args.dataset / "images"

    # Junta as anotações de todos os JSONs antes de sortear (antes cada JSON era sorteado separadamente).
    annotations: dict[str, dict] = {}
    for json_file in sorted(json_dir.rglob("*.json")):
        with open(json_file, encoding="utf-8") as f:
            for info in json.load(f).values():
                name = info.get("filename")
                if name and (images_dir / name).exists():
                    annotations[name] = info

    if not annotations:
        raise SystemExit(f"Nenhuma imagem anotada encontrada (json: {json_dir}, imagens: {images_dir})")

    names = sorted(annotations)
    random.Random(args.seed).shuffle(names)
    cut = max(1, int(len(names) * args.train_ratio))
    splits = {"train": names[:cut], "val": names[cut:]}

    counts = {}
    for split, items in splits.items():
        (args.dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
        saved = 0
        for name in items:
            src = images_dir / name
            img = cv2.imread(str(src))
            if img is None:
                continue
            lines = via_regions_to_yolo(annotations[name], img.shape[1], img.shape[0])
            if not lines:
                continue
            (args.dataset / "labels" / split / f"{Path(name).stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            shutil.copy2(src, args.dataset / "images" / split / name)
            saved += 1
        counts[split] = saved

    print(f"Treino: {counts['train']} | Validação: {counts['val']} -> {args.dataset}")


if __name__ == "__main__":
    main()
