"""Worker opcional (RAG_AUTO_INGEST=true): ingere cada página assim que é transcrita.

Desligado por padrão: normalmente é melhor ingerir depois da revisão no site
(`python -m htr_rag ingest-site`), para não indexar texto ainda não revisado.
"""

from __future__ import annotations

from pathlib import Path

from htr_common.broker import RedisStreamBroker, default_consumer_name
from htr_common.config import get_settings
from htr_common.logs import setup_logging
from htr_common.messages import TOPIC_TRANSCRIBED, PageTranscribed
from htr_rag.ingest import ingest_pages
from htr_rag.store import get_vector_store

SERVICE = "rag-ingest"


def run_worker() -> None:
    log = setup_logging(SERVICE)
    settings = get_settings()
    if not settings.rag_auto_ingest:
        log.warning("RAG_AUTO_INGEST está desligado; o worker vai consumir a fila mesmo assim.")
    broker = RedisStreamBroker(settings.redis_url, settings.queue_prefix)
    store = get_vector_store(settings)
    consumer = default_consumer_name(SERVICE)

    log.info("Aguardando páginas transcritas em %s", broker.stream(TOPIC_TRANSCRIBED))
    while True:
        for delivery in broker.consume(TOPIC_TRANSCRIBED, SERVICE, consumer, count=8, block_ms=5000):
            msg = PageTranscribed.from_dict(delivery.data)
            try:
                for page_id, chunks in ingest_pages(store, Path(msg.output_dir), [msg.page_id]):
                    log.info("%s: %d chunks indexados", page_id, chunks)
            except Exception:  # noqa: BLE001
                log.exception("Falha ao indexar %s", msg.page_id)
            finally:
                delivery.ack()
