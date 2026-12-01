"""Treino (ou fine-tuning) do YOLO de segmentação de linhas.

Os pesos vão direto para o registro de modelos: data/models/line_detection/<nome>/weights/best.pt.
Para usar no pipeline, aponte LINE_MODEL_PATH no .env para o best.pt novo.

Exemplo (fine-tuning da v17 com o VGG V2):
    python training/line_detection/train.py \
        --data training/line_detection/configs/vgg_v2.yaml \
        --base data/models/line_detection/extrator_linhas_v17/weights/best.pt \
        --name extrator_linhas_v18
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml

from htr_common.config import get_settings


def resolve_dataset_yaml(config_path: Path, datasets_root: Path) -> Path:
    """Transforma o 'path' relativo do config em absoluto (o Ultralytics resolve relativos
    contra a pasta global dele, não contra o projeto)."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset_path = Path(cfg["path"])
    if not dataset_path.is_absolute():
        dataset_path = (datasets_root / dataset_path).resolve()
    if not dataset_path.exists():
        raise SystemExit(f"Dataset não encontrado: {dataset_path}")
    cfg["path"] = str(dataset_path)
    tmp = Path(tempfile.mkdtemp(prefix="yolo_cfg_")) / config_path.name
    tmp.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return tmp


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Config do dataset (training/line_detection/configs)")
    parser.add_argument("--base", required=True, help="Pesos iniciais (.pt) ou nome de modelo do Ultralytics")
    parser.add_argument("--name", required=True, help="Nome da versão, ex.: extrator_linhas_v18")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024, help="Alta para não borrar caligrafia pequena")
    parser.add_argument("--batch", type=int, default=2, help="2 cabe em 12 GB de VRAM com imgsz 1024")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_yaml = resolve_dataset_yaml(args.data, settings.data_dir / "datasets" / "line_detection")
    project = settings.data_dir / "models" / "line_detection"

    model = YOLO(args.base)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(project),
        name=args.name,
        exist_ok=False,
        amp=True,
    )
    print(f"Pesos salvos em {project / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
