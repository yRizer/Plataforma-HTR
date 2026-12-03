"""Ingestão de texto no banco vetorial.

A fonte principal são as páginas do pipeline (HTR_OUTPUT_DIR). Para cada
linha usa a transcrição revisada no site, quando existir, e cai para o texto
previsto pelo modelo quando não existir. Assim o acervo melhora conforme a
revisão humana avança, e basta reingerir a página.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from htr_common.config import get_settings
from htr_common.contract import LINE_EXT, PageOutput

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
# Teto de chunks por página usado para limpar chunks antigos ao reingerir.
MAX_CHUNKS_PER_PAGE = 1000

_PAGE_RE = re.compile(r"^(?P<fonte>.+?)_pagina_(?P<num>\d+)$")


def default_site_db_path() -> Path:
    env = os.getenv("SITE_DB_PATH")
    if env:
        return Path(env)
    return get_settings().root.parent / "Site Transcrição HTR" / "backend" / "db.json"


def load_site_reviews(db_path: Path | str) -> dict[str, str]:
    """Transcrições revisadas no site: {'<pagina>/linha_recortada_001.png': 'texto'}."""
    with open(db_path, encoding="utf-8") as f:
        db = json.load(f)
    return {k: v for k, v in (db.get("transcricoes") or {}).items() if isinstance(v, str)}


@dataclass
class PageText:
    page_id: str
    text: str
    total_lines: int
    reviewed_lines: int

    @property
    def metadata(self) -> dict:
        match = _PAGE_RE.match(self.page_id)
        return {
            "page_id": self.page_id,
            "fonte": match.group("fonte") if match else self.page_id,
            "pagina": int(match.group("num")) if match else None,
            "linhas_total": self.total_lines,
            "linhas_revisadas": self.reviewed_lines,
            "tipo_documento": "manuscrito",
        }


def build_page_text(page: PageOutput, reviews: dict[str, str] | None = None) -> PageText:
    reviews = reviews or {}
    records = page.read_records()
    lines, reviewed = [], 0
    for lid in sorted(records):
        key = f"{page.page_id}/{lid}{LINE_EXT}"
        if key in reviews:
            reviewed += 1
            text = reviews[key]
        else:
            text = records[lid].texto_previsto
        if text and text.strip():
            lines.append(text.strip())
    return PageText(page.page_id, "\n".join(lines), len(records), reviewed)


def split_text(text: str):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)


def _chunk_id(key: str, index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"htr:{key}:{index}"))


def upsert_text(store, key: str, text: str, metadata: dict) -> int:
    """Substitui todos os chunks de `key` (página ou documento) pelos do texto atual."""
    from langchain_core.documents import Document

    chunks = split_text(text) if text.strip() else []
    store.delete(ids=[_chunk_id(key, i) for i in range(MAX_CHUNKS_PER_PAGE)])
    if chunks:
        docs = [Document(page_content=c, metadata={**metadata, "chunk": i}) for i, c in enumerate(chunks)]
        store.add_documents(docs, ids=[_chunk_id(key, i) for i in range(len(chunks))])
    return len(chunks)


def ingest_pages(
    store, output_dir: Path, page_ids: list[str] | None = None, reviews: dict[str, str] | None = None,
    only_reviewed: bool = False,
) -> list[tuple[str, int]]:
    """Ingere páginas do pipeline. Sem `page_ids`, ingere todas as pastas de `output_dir`."""
    if page_ids is None:
        page_ids = sorted(p.name for p in Path(output_dir).iterdir() if p.is_dir())
    done = []
    for page_id in page_ids:
        page_text = build_page_text(PageOutput(output_dir, page_id), reviews)
        if only_reviewed and page_text.reviewed_lines == 0:
            continue
        done.append((page_id, upsert_text(store, f"page:{page_id}", page_text.text, page_text.metadata)))
    return done


def ingest_json_document(store, json_path: Path) -> int:
    """Ingere um texto avulso no formato {"texto": "...", "metadata": {...}}."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    return upsert_text(store, f"doc:{Path(json_path).stem}", data["texto"], data.get("metadata", {}))
