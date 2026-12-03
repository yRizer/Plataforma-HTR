"""CLI do orquestrador. É o substituto direto do antigo teste_YOLO.py.

    python -u -m htr_pipeline run                      # processa tudo em HTR_INBOX_DIR -> HTR_OUTPUT_DIR
    python -u -m htr_pipeline run arquivo.pdf img.jpg  # arquivos específicos (PDFs são convertidos)
    python -u -m htr_pipeline run --mode parallel      # força o modo paralelo (precisa de Redis + workers)
    python -m htr_pipeline api                         # sobe a API HTTP (porta HTR_API_PORT, padrão 8100)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from htr_common.config import get_settings
from htr_common.contract import list_images


def _echo(message: str) -> None:
    print(message, flush=True)


def cmd_run(args) -> int:
    from htr_pipeline.pipeline import build_pipeline, expand_inputs, new_job_id

    settings = get_settings()
    inbox = args.input or settings.inbox_dir
    output = args.output or settings.output_dir
    output.mkdir(parents=True, exist_ok=True)

    if args.files:
        images = expand_inputs(args.files, inbox, dpi=args.dpi)
    else:
        # PDFs deixados na pasta de entrada viram '<pdf>_pagina_NNN.jpg' ao lado deles.
        pdfs = sorted(p for p in inbox.glob("*") if p.suffix.lower() == ".pdf")
        if pdfs:
            expand_inputs(pdfs, inbox, dpi=args.dpi)
        images = list_images(inbox)

    if not images:
        _echo(f"Nenhuma imagem encontrada em '{inbox}'.")
        return 0

    mode = args.mode or settings.mode
    _echo(f"Modo {mode}: {len(images)} página(s) -> {output}")
    job = build_pipeline(settings, mode).run(new_job_id(), images, output, echo=_echo)
    _echo(
        f"Finalizado: {job.get('transcribed', 0)} página(s) transcrita(s), {job.get('failed', 0)} com erro."
    )
    return 1 if job.get("status") == "error" else 0


def cmd_api(args) -> int:
    import uvicorn

    uvicorn.run("htr_pipeline.api:app", host=args.host, port=args.port, reload=False)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="htr_pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Processa páginas (detecção + transcrição)")
    run.add_argument("files", nargs="*", type=Path, help="Imagens/PDFs. Sem argumentos usa HTR_INBOX_DIR")
    run.add_argument("--input", type=Path, default=None, help="Pasta de entrada (padrão: HTR_INBOX_DIR)")
    run.add_argument("--output", type=Path, default=None, help="Pasta de saída (padrão: HTR_OUTPUT_DIR)")
    run.add_argument("--mode", choices=["sequential", "parallel"], default=None, help="Padrão: HTR_MODE")
    run.add_argument("--dpi", type=int, default=None, help="DPI para renderizar PDFs")

    api = sub.add_parser("api", help="Sobe a API HTTP do pipeline")
    api.add_argument("--host", default=os.getenv("HTR_API_HOST", "0.0.0.0"))
    api.add_argument("--port", type=int, default=int(os.getenv("HTR_API_PORT", "8100")))

    args = parser.parse_args()
    sys.exit(cmd_run(args) if args.cmd == "run" else cmd_api(args))


if __name__ == "__main__":
    main()
