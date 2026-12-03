"""CLI do serviço de transcrição.

    python -m htr_transcription worker                    # modo paralelo (consome do Redis)
    python -m htr_transcription read linha.png [...]      # lê recortes avulsos e mostra a confiança por token
    python -m htr_transcription page <pasta_da_pagina>    # (re)transcreve uma página já recortada
"""

from __future__ import annotations

import argparse
from pathlib import Path

from htr_common.config import get_settings
from htr_common.contract import PageOutput
from htr_common.logs import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(prog="htr_transcription")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker", help="Consome linhas da fila Redis (modo paralelo)")
    read = sub.add_parser("read", help="Transcreve recortes de linha avulsos")
    read.add_argument("images", nargs="+", type=Path)
    page = sub.add_parser("page", help="Transcreve todas as linhas de pastas de página")
    page.add_argument("page_dirs", nargs="+", type=Path)
    args = parser.parse_args()

    if args.cmd == "worker":
        from htr_transcription.worker import run_worker

        run_worker()
        return

    setup_logging("transcription")
    from htr_transcription.recognizer import LineRecognizer

    recognizer = LineRecognizer.from_settings(get_settings())

    if args.cmd == "read":
        for path, pred in zip(args.images, recognizer.recognize_paths(args.images)):
            print(f"\n{path.name}: '{pred.text}'  (confiança média {pred.confidence:.2%})")
            for tok in pred.tokens:
                visual = tok.token if tok.token.strip() else "[ESPAÇO]"
                print(f"   {visual:15} -> {tok.prob:>7.2%}")
        return

    from htr_transcription.page import transcribe_pages

    pages = []
    for page_dir in args.page_dirs:
        page_out = PageOutput(page_dir.parent, page_dir.name)
        pages.append((page_out, list(page_out.read_records())))
    transcribe_pages(recognizer, pages)
    print(f"{len(pages)} página(s) transcrita(s).")


if __name__ == "__main__":
    main()
