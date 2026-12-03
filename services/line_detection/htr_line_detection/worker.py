"""Worker do modo paralelo: consome páginas, publica linhas recortadas."""

from __future__ import annotations

from htr_common.broker import RedisStreamBroker, default_consumer_name
from htr_common.config import get_settings
from htr_common.contract import PageOutput
from htr_common.jobs import STAGE_DETECTED, STAGE_FAILED, RedisJobStore
from htr_common.logs import setup_logging
from htr_common.messages import TOPIC_LINES, TOPIC_PAGES, LinesReady, PageTask
from htr_line_detection.detector import LineDetector

SERVICE = "line-detection"


def run_worker() -> None:
    log = setup_logging(SERVICE)
    settings = get_settings()
    broker = RedisStreamBroker(settings.redis_url, settings.queue_prefix)
    jobs = RedisJobStore(broker.client, settings.queue_prefix)
    detector = LineDetector.from_settings(settings)
    consumer = default_consumer_name(SERVICE)

    log.info("Aguardando páginas em %s (consumidor %s)", broker.stream(TOPIC_PAGES), consumer)
    while True:
        broker.claim_stale(TOPIC_PAGES, SERVICE, consumer)
        for delivery in broker.consume(TOPIC_PAGES, SERVICE, consumer, count=1, block_ms=5000):
            task = PageTask.from_dict(delivery.data)
            try:
                line_ids = detector.detect(task.image_path, PageOutput(task.output_dir, task.page_id))
                jobs.mark(task.job_id, task.page_id, STAGE_DETECTED, f"[YOLO] {task.page_id}: {len(line_ids)} linhas")
                broker.publish(
                    TOPIC_LINES,
                    LinesReady(task.job_id, task.page_id, task.output_dir, line_ids).to_dict(),
                )
            except Exception as exc:  # noqa: BLE001 - registra e segue para a próxima página
                log.exception("Falha ao processar %s", task.page_id)
                jobs.mark(task.job_id, task.page_id, STAGE_FAILED, f"[YOLO] ERRO em {task.page_id}: {exc}")
            finally:
                delivery.ack()
