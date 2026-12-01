"""Fila entre serviços baseada em Redis Streams (usada só no modo paralelo).

Por que Streams e não uma lista com polling:
- XREADGROUP com BLOCK faz o worker dormir até chegar algo (sem polling);
- consumer groups permitem subir N workers do mesmo serviço sem processar
  a mesma página duas vezes;
- cada mensagem só sai da fila com XACK: se um worker cair no meio, a
  mensagem continua pendente e é reprocessada (ver `claim_stale`).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from dataclasses import dataclass

log = logging.getLogger(__name__)

RETRY_DELAY_S = 3


@dataclass
class Delivery:
    stream: str
    group: str
    message_id: str
    data: dict
    _client: object

    def ack(self) -> None:
        self._client.xack(self.stream, self.group, self.message_id)  # type: ignore[attr-defined]


def default_consumer_name(service: str) -> str:
    return f"{service}-{socket.gethostname()}-{os.getpid()}"


class RedisStreamBroker:
    # Precisa ser maior que o BLOCK do XREADGROUP; o redis-py 8 usa 5 s por padrão,
    # o que derrubava o worker ocioso exatamente no fim de cada espera.
    SOCKET_TIMEOUT_S = 60

    def __init__(self, url: str, prefix: str = "htr"):
        import redis

        self.client = redis.Redis.from_url(
            url,
            decode_responses=True,
            socket_timeout=self.SOCKET_TIMEOUT_S,
            socket_connect_timeout=10,
            health_check_interval=30,
        )
        self.prefix = prefix
        self._groups_ready: set[tuple[str, str]] = set()
        self._pending_drained: set[tuple[str, str, str]] = set()

    def stream(self, topic: str) -> str:
        return f"{self.prefix}:stream:{topic}"

    def ping(self) -> bool:
        return bool(self.client.ping())

    def publish(self, topic: str, payload: dict) -> str:
        return self.client.xadd(self.stream(topic), {"data": json.dumps(payload, ensure_ascii=False)})

    def _ensure_group(self, stream: str, group: str) -> None:
        if (stream, group) in self._groups_ready:
            return
        import redis

        try:
            self.client.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._groups_ready.add((stream, group))

    def consume(
        self, topic: str, group: str, consumer: str, count: int = 1, block_ms: int = 5000
    ) -> list[Delivery]:
        """Lê até `count` mensagens. Bloqueia até `block_ms` se a fila estiver vazia.

        Na primeira chamada devolve primeiro o que ficou pendente para este
        consumidor (ex.: o processo caiu antes do ack).
        """
        import redis

        stream = self.stream(topic)
        key = (stream, group, consumer)
        start_id = ">" if key in self._pending_drained else "0"
        try:
            self._ensure_group(stream, group)
            resp = self.client.xreadgroup(
                group, consumer, {stream: start_id}, count=count, block=None if start_id == "0" else block_ms
            )
        except (redis.ConnectionError, redis.TimeoutError) as exc:
            # Redis reiniciou ou a rede oscilou: espera e deixa o laço do worker tentar de novo.
            log.warning("Redis indisponível (%s); nova tentativa em %ds", exc, RETRY_DELAY_S)
            self._groups_ready.discard((stream, group))
            time.sleep(RETRY_DELAY_S)
            return []
        entries = resp[0][1] if resp else []
        if start_id == "0" and not entries:
            self._pending_drained.add(key)
            return self.consume(topic, group, consumer, count, block_ms)

        deliveries = []
        for msg_id, fields in entries:
            if not fields:  # mensagem pendente que já foi apagada do stream
                self.client.xack(stream, group, msg_id)
                continue
            deliveries.append(Delivery(stream, group, msg_id, json.loads(fields["data"]), self.client))
        return deliveries

    def claim_stale(self, topic: str, group: str, consumer: str, min_idle_ms: int = 10 * 60_000) -> int:
        """Assume mensagens pendentes há muito tempo em outros consumidores (worker que morreu)."""
        import redis

        stream = self.stream(topic)
        try:
            self._ensure_group(stream, group)
            _, claimed, *_ = self.client.xautoclaim(stream, group, consumer, min_idle_time=min_idle_ms, count=100)
        except (redis.ConnectionError, redis.TimeoutError):
            return 0  # consume() trata a indisponibilidade logo em seguida
        if claimed:
            log.warning("Reassumidas %d mensagens paradas em %s", len(claimed), stream)
            # Elas entram na lista de pendentes deste consumidor; força reler a partir de "0".
            self._pending_drained.discard((stream, group, consumer))
        return len(claimed)
