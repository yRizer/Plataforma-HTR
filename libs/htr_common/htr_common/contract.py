"""Contrato de saída do pipeline: o formato que o site de transcrição consome.

Cada página processada vira uma pasta dentro de HTR_OUTPUT_DIR:

    <output>/<pagina>/
        resultado_visual_poligonos.jpg   # página com os polígonos desenhados
        linha_recortada_001.png          # recorte de cada linha, em ordem de leitura
        linha_recortada_002.png
        ...
        coordenadas.json                 # um registro por linha (ver LineRecord)

O site (Site Transcrição HTR/backend) lê exatamente esses nomes. Se algum mudar,
mude aqui e no site ao mesmo tempo.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

VISUAL_FILENAME = "resultado_visual_poligonos.jpg"
COORDS_FILENAME = "coordenadas.json"
LINE_PREFIX = "linha_recortada_"
LINE_EXT = ".png"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def line_id(index: int) -> str:
    """Identificador da linha (base 1), ex.: line_id(1) -> 'linha_recortada_001'."""
    return f"{LINE_PREFIX}{index:03d}"


@dataclass
class TokenProb:
    token: str
    prob: float


@dataclass
class LineRecord:
    coordenadas_globais_dp: list[list[float]]
    texto_previsto: str = ""
    confianca_frase: float = 0.0
    detalhes_tokens: list[TokenProb] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "LineRecord":
        return cls(
            coordenadas_globais_dp=data.get("coordenadas_globais_dp", []),
            texto_previsto=data.get("texto_previsto", ""),
            confianca_frase=float(data.get("confianca_frase", 0.0)),
            detalhes_tokens=[TokenProb(**t) for t in data.get("detalhes_tokens", [])],
        )


class PageOutput:
    """Acesso à pasta de saída de uma página."""

    def __init__(self, output_dir: Path | str, page_id: str):
        self.page_id = page_id
        self.dir = Path(output_dir) / page_id

    def ensure(self) -> "PageOutput":
        self.dir.mkdir(parents=True, exist_ok=True)
        return self

    @property
    def visual_path(self) -> Path:
        return self.dir / VISUAL_FILENAME

    @property
    def coords_path(self) -> Path:
        return self.dir / COORDS_FILENAME

    def line_path(self, lid: str) -> Path:
        return self.dir / f"{lid}{LINE_EXT}"

    def read_records(self) -> dict[str, LineRecord]:
        if not self.coords_path.exists():
            return {}
        with open(self.coords_path, encoding="utf-8") as f:
            raw = json.load(f)
        return {lid: LineRecord.from_dict(rec) for lid, rec in raw.items()}

    def write_records(self, records: dict[str, LineRecord]) -> None:
        """Grava coordenadas.json de forma atômica (o site pode estar lendo ao mesmo tempo)."""
        self.ensure()
        payload = {lid: asdict(rec) for lid, rec in records.items()}
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".coordenadas.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=4, ensure_ascii=False)
            os.replace(tmp, self.coords_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def page_id_for(image_path: Path | str) -> str:
    """Nome da pasta de saída de uma imagem de entrada (nome do arquivo sem extensão)."""
    return Path(image_path).stem


def list_images(folder: Path | str) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
