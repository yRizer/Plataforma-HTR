"""CLI do pré-processamento.

    python -m htr_preprocessing pdf2img documento.pdf --output data/pipeline/inbox [--dpi 360] [--binarize]
    python -m htr_preprocessing binarize pasta_ou_imagens... --output pasta_saida
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from tqdm import tqdm

from htr_common.contract import IMAGE_EXTENSIONS
from htr_preprocessing.pdf_pages import DEFAULT_DPI, pdf_to_images


def _binarize_file(src: str, out_dir: str) -> str:
    from htr_preprocessing.binarize import binarize

    image = cv2.imread(src)
    out = Path(out_dir) / f"{Path(src).stem}.png"
    cv2.imwrite(str(out), binarize(image))
    return str(out)


def _collect_images(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            files.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS))
        else:
            files.append(item)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(prog="htr_preprocessing")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p2i = sub.add_parser("pdf2img", help="Converte PDFs em imagens de página")
    p2i.add_argument("pdfs", nargs="+", type=Path)
    p2i.add_argument("--output", type=Path, required=True)
    p2i.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    p2i.add_argument("--binarize", action="store_true", help="Salva as páginas já binarizadas (PNG)")

    bin_ = sub.add_parser("binarize", help="Binariza imagens (CLAHE + limiar adaptativo)")
    bin_.add_argument("inputs", nargs="+", type=Path)
    bin_.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.cmd == "pdf2img":
        for pdf in args.pdfs:
            pages = pdf_to_images(pdf, args.output, dpi=args.dpi, binarized=args.binarize)
            print(f"{pdf.name}: {len(pages)} página(s) -> {args.output}")
        return

    images = _collect_images(args.inputs)
    with ProcessPoolExecutor() as pool:
        list(tqdm(pool.map(_binarize_file, map(str, images), [str(args.output)] * len(images)),
                  total=len(images), desc="Binarizando"))


if __name__ == "__main__":
    main()
