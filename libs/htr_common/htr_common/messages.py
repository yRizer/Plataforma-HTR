"""Mensagens trocadas entre os serviços no modo paralelo.

Fluxo:
    orquestrador --(pages)--> line-detection --(lines)--> transcription --(transcribed)--> rag / notificações

As mensagens carregam apenas caminhos no armazenamento compartilhado
(HTR_OUTPUT_DIR), nunca as imagens: a fila fica leve e qualquer serviço
pode reler o resultado a partir do disco.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

TOPIC_PAGES = "pages"
TOPIC_LINES = "lines"
TOPIC_TRANSCRIBED = "transcribed"


class _Message:
    def to_dict(self) -> dict:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict):
        names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class PageTask(_Message):
    """Uma página (imagem) que precisa ter as linhas detectadas."""

    job_id: str
    page_id: str
    image_path: str
    output_dir: str


@dataclass
class LinesReady(_Message):
    """Linhas de uma página recortadas e prontas para transcrição."""

    job_id: str
    page_id: str
    output_dir: str
    line_ids: list[str]


@dataclass
class PageTranscribed(_Message):
    """Página com texto previsto para todas as linhas."""

    job_id: str
    page_id: str
    output_dir: str
