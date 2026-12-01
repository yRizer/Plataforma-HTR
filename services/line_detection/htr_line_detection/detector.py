"""Detecção de linhas com YOLO (segmentação), ordenação e recorte."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from htr_common.contract import LINE_EXT, LINE_PREFIX, LineRecord, PageOutput, line_id
from htr_common.geometry import crop_polygon, order_lines, simplify_polygon_dp

log = logging.getLogger(__name__)


class LineDetector:
    """Carrega o modelo uma vez e processa quantas páginas forem necessárias."""

    def __init__(
        self,
        model_path: Path | str,
        conf: float = 0.3,
        iou: float = 0.43,
        dp_tolerance: float = 0.005,
        imgsz: int | None = None,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo YOLO não encontrado: {model_path}")
        log.info("Carregando modelo YOLO de %s", model_path)
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.iou = iou
        self.dp_tolerance = dp_tolerance
        self.imgsz = imgsz
        self.device = device

    @classmethod
    def from_settings(cls, settings) -> "LineDetector":
        return cls(
            settings.line_model_path,
            conf=settings.yolo_conf,
            iou=settings.yolo_iou,
            dp_tolerance=settings.dp_tolerance,
            imgsz=settings.yolo_imgsz,
            device=settings.resolved_device(),
        )

    def detect(self, image_path: Path | str, page: PageOutput) -> list[str]:
        """Detecta, ordena e recorta as linhas de uma imagem.

        Grava na pasta da página a imagem com os polígonos, um PNG por linha e
        o coordenadas.json com o texto ainda vazio. Devolve os ids das linhas
        na ordem de leitura.
        """
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Não foi possível ler a imagem {image_path}")

        page.ensure()
        # Reprocessamento: remove recortes antigos para não misturar com os novos.
        for old in page.dir.glob(f"{LINE_PREFIX}*{LINE_EXT}"):
            old.unlink()

        predict_kwargs = dict(conf=self.conf, iou=self.iou, retina_masks=True, end2end=False, verbose=False)
        if self.imgsz:
            predict_kwargs["imgsz"] = self.imgsz
        if self.device:
            predict_kwargs["device"] = self.device
        result = self.model.predict(str(image_path), **predict_kwargs)[0]
        result.save(str(page.visual_path), labels=False, conf=False, boxes=False)

        if result.masks is None:
            page.write_records({})
            return []

        lines = []
        for polygon in result.masks.xy:
            points = np.array(polygon, dtype=np.int32)
            if len(points) < 3:
                continue
            x, y, w, h = cv2.boundingRect(points)
            lines.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "points": points,
                }
            )

        records: dict[str, LineRecord] = {}
        for index, line in enumerate(order_lines(lines, image.shape[1]), start=1):
            lid = line_id(index)
            cv2.imwrite(str(page.line_path(lid)), crop_polygon(image, line["points"]))
            records[lid] = LineRecord(
                coordenadas_globais_dp=simplify_polygon_dp(line["points"], self.dp_tolerance)
            )

        page.write_records(records)
        return list(records)
