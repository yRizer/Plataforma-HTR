"""Conversão de PDFs em imagens de página, em paralelo (uma página por processo)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2

from htr_common.pdf import page_count, page_image_name, render_page

DEFAULT_DPI = 360


def _render_one(pdf_path: str, index: int, out_dir: str, dpi: int, binarized: bool) -> str:
    rgb = render_page(pdf_path, index, dpi)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if binarized:
        from htr_preprocessing.binarize import binarize

        out_path = Path(out_dir) / page_image_name(pdf_path, index, ".png")
        cv2.imwrite(str(out_path), binarize(bgr))
    else:
        out_path = Path(out_dir) / page_image_name(pdf_path, index, ".jpg")
        cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(out_path)


def pdf_to_images(
    pdf_path: Path | str,
    out_dir: Path | str,
    dpi: int = DEFAULT_DPI,
    binarized: bool = False,
    workers: int | None = None,
) -> list[Path]:
    """Gera '<pdf>_pagina_001.jpg', ... em `out_dir` (mesmo padrão de nome do site)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = page_count(pdf_path)
    if total == 0:
        return []
    if workers == 1 or total == 1:
        return [Path(_render_one(str(pdf_path), i, str(out_dir), dpi, binarized)) for i in range(total)]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_render_one, str(pdf_path), i, str(out_dir), dpi, binarized) for i in range(total)]
        paths = [Path(f.result()) for f in as_completed(futures)]
    return sorted(paths)
