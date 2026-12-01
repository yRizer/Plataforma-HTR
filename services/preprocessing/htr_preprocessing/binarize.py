"""Binarização de páginas: CLAHE + limiar adaptativo gaussiano + limpeza de ruído por área."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BinarizeParams:
    clahe_clip_limit: float = 1.5
    clahe_grid_size: tuple[int, int] = (4, 4)
    block_size: int = 9
    c_constant: int = 5
    min_noise_area: int = 20


def remove_small_components(binary_white_bg: np.ndarray, min_area: int) -> np.ndarray:
    """Remove manchas de tinta menores que `min_area` pixels."""
    inverted = cv2.bitwise_not(binary_white_bg)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return cv2.bitwise_not(np.where(keep[labels], 255, 0).astype(np.uint8))


def binarize(image: np.ndarray, params: BinarizeParams = BinarizeParams()) -> np.ndarray:
    """Recebe RGB/BGR ou tons de cinza e devolve imagem binária com fundo branco."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=params.clahe_clip_limit, tileGridSize=params.clahe_grid_size)
    binary = cv2.adaptiveThreshold(
        clahe.apply(gray), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        params.block_size, params.c_constant,
    )
    binary = cv2.medianBlur(binary, 3)
    return remove_small_components(binary, params.min_noise_area)
