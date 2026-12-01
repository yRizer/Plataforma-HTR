"""Renderização de páginas de PDF (PyMuPDF)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np


def page_count(pdf_path: Path | str) -> int:
    import fitz

    with fitz.open(str(pdf_path)) as doc:
        return len(doc)


def render_page(pdf_path: Path | str, page_index: int, dpi: int) -> np.ndarray:
    """Renderiza uma página como array RGB (H, W, 3)."""
    import fitz

    with fitz.open(str(pdf_path)) as doc:
        pix = doc.load_page(page_index).get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if pix.n == 1:
            img = np.repeat(img, 3, axis=2)
        return img.copy()


def page_image_name(pdf_path: Path | str, page_index: int, ext: str = ".jpg") -> str:
    """Mesmo padrão de nome usado pelo site: '<pdf>_pagina_001.jpg'."""
    return f"{Path(pdf_path).stem}_pagina_{page_index + 1:03d}{ext}"


def iter_pages(pdf_path: Path | str, dpi: int) -> Iterator[tuple[int, np.ndarray]]:
    for i in range(page_count(pdf_path)):
        yield i, render_page(pdf_path, i, dpi)
