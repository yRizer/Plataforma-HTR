"""CLI do serviço de detecção de linhas.

    python -m htr_line_detection worker                      # modo paralelo (consome do Redis)
    python -m htr_line_detection detect img1.jpg img2.jpg    # avulso, grava em HTR_OUTPUT_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

from htr_common.config import get_settings
from htr_common.contract import PageOutput, page_id_for
from htr_common.logs import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(prog="htr_line_detection")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker", help="Consome páginas da fila Redis (modo paralelo)")
    detect = sub.add_parser("detect", help="Detecta linhas de imagens avulsas")
    detect.add_argument("images", nargs="+", type=Path)
    detect.add_argument("--output", type=Path, default=None, help="Padrão: HTR_OUTPUT_DIR")
    args = parser.parse_args()

    if args.cmd == "worker":
        from htr_line_detection.worker import run_worker

        run_worker()
        return

    log = setup_logging("line-detection")
    settings = get_settings()
    from htr_line_detection.detector import LineDetector

    detector = LineDetector.from_settings(settings)
    output = args.output or settings.output_dir
    for image in args.images:
        page = PageOutput(output, page_id_for(image))
        line_ids = detector.detect(image, page)
        log.info("%s: %d linhas -> %s", image.name, len(line_ids), page.dir)


if __name__ == "__main__":
    main()
