"""CLI do serviço de RAG.

    python -m htr_rag ingest-site [--db caminho/db.json] [--only-reviewed]   # páginas + revisões do site
    python -m htr_rag ingest-pages <page_id> [...]                         # só texto previsto pelo modelo
    python -m htr_rag ingest-json samples/jornal_ficticio.json             # texto avulso {"texto", "metadata"}
    python -m htr_rag search "pergunta"
    python -m htr_rag chat
    python -m htr_rag reset                                                # apaga a coleção inteira
    python -m htr_rag worker                                               # modo paralelo (RAG_AUTO_INGEST)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from htr_common.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="htr_rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    site = sub.add_parser("ingest-site", help="Ingere as páginas usando as revisões do site quando houver")
    site.add_argument("--db", type=Path, default=None, help="db.json do site (padrão: SITE_DB_PATH)")
    site.add_argument("--only-reviewed", action="store_true", help="Ignora páginas sem nenhuma linha revisada")
    pages = sub.add_parser("ingest-pages", help="Ingere páginas do pipeline (texto previsto)")
    pages.add_argument("page_ids", nargs="*", help="Sem argumentos: todas as páginas")
    js = sub.add_parser("ingest-json", help="Ingere um texto avulso em JSON")
    js.add_argument("path", type=Path)
    search = sub.add_parser("search", help="Busca por similaridade")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    sub.add_parser("chat", help="Conversa com o agente de pesquisa")
    sub.add_parser("reset", help="Apaga a coleção do banco vetorial")
    sub.add_parser("worker", help="Indexa páginas transcritas vindas da fila")
    args = parser.parse_args()

    if args.cmd == "chat":
        from htr_rag.agent import chat_loop

        chat_loop()
        return
    if args.cmd == "worker":
        from htr_rag.worker import run_worker

        run_worker()
        return

    from htr_rag.store import get_vector_store

    settings = get_settings()
    store = get_vector_store(settings)

    if args.cmd == "ingest-site":
        from htr_rag.ingest import default_site_db_path, ingest_pages, load_site_reviews

        db_path = args.db or default_site_db_path()
        reviews = load_site_reviews(db_path)
        print(f"{len(reviews)} linhas revisadas lidas de {db_path}")
        done = ingest_pages(store, settings.output_dir, reviews=reviews, only_reviewed=args.only_reviewed)
        print(f"{len(done)} página(s) indexada(s), {sum(c for _, c in done)} chunks.")
    elif args.cmd == "ingest-pages":
        from htr_rag.ingest import ingest_pages

        done = ingest_pages(store, settings.output_dir, args.page_ids or None)
        print(f"{len(done)} página(s) indexada(s), {sum(c for _, c in done)} chunks.")
    elif args.cmd == "ingest-json":
        from htr_rag.ingest import ingest_json_document

        print(f"{ingest_json_document(store, args.path)} chunks indexados.")
    elif args.cmd == "search":
        from htr_rag.agent import format_results

        print(format_results(store.similarity_search(args.query, k=args.k)))
    elif args.cmd == "reset":
        store.delete_collection()
        print(f"Coleção '{settings.pgvector_collection}' apagada.")


if __name__ == "__main__":
    main()
