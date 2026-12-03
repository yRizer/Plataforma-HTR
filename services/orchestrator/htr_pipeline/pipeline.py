"""Execução do pipeline em modo sequencial ou paralelo.

- Sequencial (padrão, ideal para uma única GPU): YOLO e TrOCR carregados no
  mesmo processo; cada página é detectada e transcrita antes da próxima.
- Paralelo (HTR_MODE=parallel): o orquestrador só publica as páginas na fila;
  os workers de detecção e de transcrição (processos/containers separados)
  trabalham ao mesmo tempo, cada um no seu ritmo, e podem ser escalados.

Os dois modos gravam exatamente a mesma saída (ver htr_common.contract).
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Callable

from htr_common.config import Settings
from htr_common.contract import PageOutput, page_id_for
from htr_common.jobs import (
    STAGE_DETECTED,
    STAGE_FAILED,
    STAGE_TRANSCRIBED,
    JobStore,
    MemoryJobStore,
    RedisJobStore,
)
from htr_common.messages import TOPIC_PAGES, PageTask

Printer = Callable[[str], None]


def new_job_id() -> str:
    return uuid.uuid4().hex


def expand_inputs(paths: list[Path], staging_dir: Path, dpi: int | None = None) -> list[Path]:
    """Converte PDFs em imagens de página (em `staging_dir`); imagens passam direto."""
    images: list[Path] = []
    for path in paths:
        if path.suffix.lower() == ".pdf":
            from htr_preprocessing.pdf_pages import DEFAULT_DPI, pdf_to_images

            images.extend(pdf_to_images(path, staging_dir, dpi=dpi or DEFAULT_DPI))
        else:
            images.append(path)
    return images


class SequentialPipeline:
    """Tudo no mesmo processo. Os modelos são carregados uma única vez (na 1ª execução)."""

    def __init__(self, settings: Settings, jobs: JobStore | None = None):
        self.settings = settings
        self.jobs = jobs or MemoryJobStore()
        self._detector = None
        self._recognizer = None

    def _load(self, echo: Printer) -> None:
        if self._detector is None:
            from htr_line_detection.detector import LineDetector

            echo(f"Carregando modelo YOLO de: {self.settings.line_model_path}")
            self._detector = LineDetector.from_settings(self.settings)
        if self._recognizer is None:
            from htr_transcription.recognizer import LineRecognizer

            echo(f"Carregando modelo HTR de: {self.settings.htr_model_dir}")
            self._recognizer = LineRecognizer.from_settings(self.settings)

    def run(self, job_id: str, images: list[Path], output_dir: Path, echo: Printer = print) -> dict:
        from htr_transcription.page import transcribe_pages

        self.jobs.create(job_id, [page_id_for(p) for p in images])
        self._load(echo)

        for image in images:
            page = PageOutput(output_dir, page_id_for(image))
            try:
                echo(f"Processando '{image.name}'...")
                line_ids = self._detector.detect(image, page)
                self.jobs.mark(job_id, page.page_id, STAGE_DETECTED, f"[YOLO] {page.page_id}: {len(line_ids)} linhas")
                transcribe_pages(self._recognizer, [(page, line_ids)])
                self.jobs.mark(job_id, page.page_id, STAGE_TRANSCRIBED, f"[HTR] {page.page_id}: transcrita")
                echo(f"OK: {len(line_ids)} linhas de '{image.name}' -> {page.dir}")
            except Exception as exc:  # noqa: BLE001 - segue para a próxima página
                self.jobs.mark(job_id, page.page_id, STAGE_FAILED, f"ERRO em {page.page_id}: {exc}")
                echo(f"ERRO em '{image.name}': {exc}")

        return self.jobs.get(job_id) or {}


class ParallelPipeline:
    """Publica as páginas na fila; os workers fazem o resto."""

    def __init__(self, settings: Settings):
        from htr_common.broker import RedisStreamBroker

        self.settings = settings
        self.broker = RedisStreamBroker(settings.redis_url, settings.queue_prefix)
        self.jobs = RedisJobStore(self.broker.client, settings.queue_prefix)

    def submit(self, job_id: str, images: list[Path], output_dir: Path) -> None:
        self.jobs.create(job_id, [page_id_for(p) for p in images])
        for image in images:
            task = PageTask(job_id, page_id_for(image), str(Path(image).resolve()), str(Path(output_dir).resolve()))
            self.broker.publish(TOPIC_PAGES, task.to_dict())
        self.jobs.log(job_id, f"{len(images)} página(s) enviada(s) para a fila")

    def wait(self, job_id: str, echo: Printer = print, poll_s: float = 1.0, timeout_s: float | None = None) -> dict:
        """Bloqueia até o job terminar, repassando o log dos workers para `echo`."""
        seen = 0
        started = time.monotonic()
        while True:
            job = self.jobs.get(job_id) or {}
            for line in job.get("log", [])[seen:]:
                echo(line)
            seen = len(job.get("log", []))
            if job.get("status") in {"done", "error"}:
                return job
            if timeout_s is not None and time.monotonic() - started > timeout_s:
                raise TimeoutError(f"Job {job_id} não terminou em {timeout_s}s (os workers estão rodando?)")
            time.sleep(poll_s)

    def run(self, job_id: str, images: list[Path], output_dir: Path, echo: Printer = print) -> dict:
        self.submit(job_id, images, output_dir)
        return self.wait(job_id, echo)


def build_pipeline(settings: Settings, mode: str | None = None):
    mode = (mode or settings.mode).lower()
    return ParallelPipeline(settings) if mode == "parallel" else SequentialPipeline(settings)
