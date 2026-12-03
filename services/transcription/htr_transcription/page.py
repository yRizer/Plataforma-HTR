"""Transcrição de páginas inteiras a partir da pasta gerada pela detecção de linhas."""

from __future__ import annotations

from PIL import Image

from htr_common.contract import LineRecord, PageOutput
from htr_transcription.recognizer import LineRecognizer


def transcribe_pages(recognizer: LineRecognizer, pages: list[tuple[PageOutput, list[str]]]) -> None:
    """Transcreve as linhas de uma ou mais páginas num só fluxo de lotes.

    Juntar várias páginas permite encher o lote da GPU mesmo quando cada
    página tem poucas linhas (útil no modo paralelo).
    """
    items: list[tuple[PageOutput, str, Image.Image]] = []
    for page, line_ids in pages:
        for lid in line_ids:
            items.append((page, lid, Image.open(page.line_path(lid)).convert("RGB")))

    predictions = recognizer.recognize([img for _, _, img in items]) if items else []

    by_page: dict[str, tuple[PageOutput, dict[str, LineRecord]]] = {}
    for (page, lid, _), pred in zip(items, predictions):
        if page.page_id not in by_page:
            by_page[page.page_id] = (page, page.read_records())
        record = by_page[page.page_id][1].get(lid) or LineRecord(coordenadas_globais_dp=[])
        record.texto_previsto = pred.text
        record.confianca_frase = pred.confidence
        record.detalhes_tokens = pred.tokens
        by_page[page.page_id][1][lid] = record

    for page, records in by_page.values():
        page.write_records(records)
