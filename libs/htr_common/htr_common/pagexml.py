"""Leitura de arquivos PAGE-XML (exportados pelo Transkribus)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class PageXmlLine:
    text: str | None
    points: np.ndarray  # (N, 2) int32


@dataclass
class PageXml:
    width: float | None
    height: float | None
    lines: list[PageXmlLine]


def _parse_points(points_str: str) -> np.ndarray:
    pts = []
    for p in points_str.split():
        if "," not in p:
            continue
        x, y = p.split(",")
        pts.append([int(float(x)), int(float(y))])
    return np.array(pts, dtype=np.int32)


def parse_page_xml(xml_path: Path | str) -> PageXml:
    """Extrai dimensões da página e, para cada TextLine, o polígono e o texto (se houver)."""
    from lxml import etree

    root = etree.parse(str(xml_path)).getroot()
    ns = {"ns": root.nsmap[None]}

    page = root.find(".//ns:Page", ns)
    width = float(page.get("imageWidth")) if page is not None and page.get("imageWidth") else None
    height = float(page.get("imageHeight")) if page is not None and page.get("imageHeight") else None

    lines = []
    for text_line in root.findall(".//ns:TextLine", ns):
        coords = text_line.find("./ns:Coords", ns)
        if coords is None or not coords.get("points"):
            continue
        points = _parse_points(coords.get("points"))
        if len(points) < 3:
            continue
        unicode_el = text_line.find("./ns:TextEquiv/ns:Unicode", ns)
        text = unicode_el.text if unicode_el is not None and unicode_el.text else None
        lines.append(PageXmlLine(text=text, points=points))

    return PageXml(width=width, height=height, lines=lines)


def find_image_for_xml(xml_path: Path, extensions: tuple[str, ...] = (".jpg", ".png")) -> Path | None:
    """O Transkribus guarda o XML em page/ e a imagem na pasta acima (ou ao lado)."""
    for folder in (xml_path.parent.parent, xml_path.parent):
        for ext in extensions:
            candidate = folder / f"{xml_path.stem}{ext}"
            if candidate.exists():
                return candidate
    return None
