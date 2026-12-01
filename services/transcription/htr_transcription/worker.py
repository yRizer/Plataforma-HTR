"""Worker do modo paralelo: consome linhas recortadas e grava o texto previsto.

Lê várias páginas de uma vez (até HTR_PAGES_PER_READ) para encher o lote da
GPU, mas nunca espera por mais páginas se já houver alguma disponível.
"""

from __future__ import annotations

import os

from htr_common.broker import RedisStreamBroker, default_consumer_name
from htr_common.config import get_settings
from htr_common.contract import PageOutput
from htr_common.jobs import STAGE_FAILED, STAGE_TRANSCRIBED, RedisJobStore
from htr_common.logs import setup_logging
from htr_common.messages import TOPIC_LINES, TOPIC_TRANSCRIBED, LinesReady, PageTranscribed
from htr_transcription.page import transcribe_pages
from htr_transcription.recognizer import LineRecognizer

SERVICE = "transcription"


def run_worker() -> None:
    log = setup_logging(SERVICE)
    settings = get_settings()
    broker = RedisStreamBroker(settings.redis_url, settings.queue_prefix)
    jobs = RedisJobStore(broker.client, settings.queue_prefix)
    recognizer = LineRecognizer.from_settings(settings)
    consumer = default_consumer_name(SERVICE)
    pages_per_read = int(os.getenv("HTR_PAGES_PER_READ", "4"))

    log.info("Aguardando linhas em %s (consumidor %s)", broker.stream(TOPIC_LINES), consumer)
    while True:
        broker.claim_stale(TOPIC_LINES, SERVICE, consumer)
        deliveries = broker.consume(TOPIC_LINES, SERVICE, consumer, count=pages_per_read, block_ms=5000)
        if not deliveries:
            continue

        tasks = [LinesReady.from_dict(d.data) for d in deliveries]
        try:
            transcribe_pages(recognizer, [(PageOutput(t.output_dir, t.page_id), t.line_ids) for t in tasks])
            outcome = [(t, None) for t in tasks]
        except Exception:  # noqa: BLE001 - se o lote falhar, tenta página por página
            log.exception("Falha no lote; reprocessando página a página")
            outcome = []
            for t in tasks:
                try:
                    transcribe_pages(recognizer, [(PageOutput(t.output_dir, t.page_id), t.line_ids)])
                    outcome.append((t, None))
                except Exception as exc:  # noqa: BLE001
                    log.exception("Falha ao transcrever %s", t.page_id)
                    outcome.append((t, exc))

        for (task, error), delivery in zip(outcome, deliveries):
            if error is None:
                jobs.mark(
                    task.job_id, task.page_id, STAGE_TRANSCRIBED,
                    f"[HTR] {task.page_id}: {len(task.line_ids)} linhas transcritas",
                )
                broker.publish(
                    TOPIC_TRANSCRIBED, PageTranscribed(task.job_id, task.page_id, task.output_dir).to_dict()
                )
            else:
                jobs.mark(task.job_id, task.page_id, STAGE_FAILED, f"[HTR] ERRO em {task.page_id}: {error}")
            delivery.ack()
