"""Operações de geometria usadas na detecção de linhas e na geração de datasets."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def crop_polygon(image: np.ndarray, points: np.ndarray, background: int = 255) -> np.ndarray:
    """Recorta o retângulo envolvente do polígono e pinta de `background` o que fica fora dele.

    Usado tanto no recorte das linhas detectadas pelo YOLO quanto na geração
    de datasets a partir de PAGE-XML, para que treino e inferência vejam
    recortes idênticos.
    """
    points = np.asarray(points, dtype=np.int32).copy()
    points[:, 0] = np.clip(points[:, 0], 0, image.shape[1] - 1)
    points[:, 1] = np.clip(points[:, 1], 0, image.shape[0] - 1)
    x, y, w, h = cv2.boundingRect(points)
    cropped = image[y : y + h, x : x + w]

    mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [points - np.array([x, y], dtype=np.int32)], 255)

    result = np.full_like(cropped, background)
    result[mask == 255] = cropped[mask == 255]
    return result


def simplify_polygon_dp(points: np.ndarray, tolerance: float = 0.005) -> list[list[float]]:
    """Simplifica o polígono com Douglas-Peucker (tolerância relativa ao perímetro)."""
    pts = np.asarray(points, dtype=np.float32)
    epsilon = tolerance * cv2.arcLength(pts, True)
    return cv2.approxPolyDP(pts, epsilon, True).reshape(-1, 2).tolist()


def normalize_polygon(points: Sequence[Sequence[float]], width: float, height: float) -> list[float]:
    """Converte pontos absolutos em coordenadas YOLO normalizadas [x1, y1, x2, y2, ...] em [0, 1]."""
    out: list[float] = []
    for x, y in points:
        out.append(min(1.0, max(0.0, float(x) / width)))
        out.append(min(1.0, max(0.0, float(y) / height)))
    return out


def order_lines(lines: list[dict], image_width: int) -> list[dict]:
    """Ordena as linhas em ordem de leitura, detectando página simples ou dupla.

    Cada linha precisa das chaves 'x' (esquerda), 'y' (topo) e 'w' (largura).
    Se houver um bloco de linhas em cada metade da imagem e os centros desses
    blocos estiverem a mais de 30% da largura um do outro, trata como página
    dupla: lê a esquerda inteira e depois a direita.
    """
    if not lines:
        return []

    half = image_width / 2
    left = [ln for ln in lines if ln["x"] + ln["w"] / 2 < half]
    right = [ln for ln in lines if ln["x"] + ln["w"] / 2 >= half]

    if len(left) > 3 and len(right) > 3:
        center_left = np.mean([ln["x"] + ln["w"] / 2 for ln in left])
        center_right = np.mean([ln["x"] + ln["w"] / 2 for ln in right])
        if center_right - center_left > image_width * 0.30:
            by_top = lambda ln: ln["y"]  # noqa: E731
            return sorted(left, key=by_top) + sorted(right, key=by_top)

    return sorted(lines, key=lambda ln: ln["y"])
