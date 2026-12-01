"""Configuração central lida de variáveis de ambiente (e do arquivo .env na raiz).

Todos os serviços leem daqui, então trocar um caminho ou o modo de execução
é sempre uma questão de mudar o .env, nunca o código.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _find_repo_root() -> Path:
    """Raiz do repositório: HTR_ROOT, ou a pasta que contém libs/htr_common."""
    env_root = os.getenv("HTR_ROOT")
    if env_root:
        return Path(env_root).resolve()
    for candidate in [Path(__file__).resolve(), Path.cwd().resolve()]:
        for parent in [candidate, *candidate.parents]:
            if (parent / "libs" / "htr_common").is_dir():
                return parent
    return Path.cwd().resolve()


def _load_dotenv(root: Path) -> None:
    env_file = root / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv é opcional
        return
    load_dotenv(env_file, override=False)


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "sim", "on"}


def _path(name: str, default: Path) -> Path:
    """Caminhos relativos no .env são relativos à raiz do repositório, não ao diretório atual."""
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_find_repo_root() / path).resolve()


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path

    # --- Pipeline ---
    mode: str  # "sequential" | "parallel"
    inbox_dir: Path
    output_dir: Path
    device: str  # "auto" | "cuda" | "cpu" | "cuda:0" ...

    # --- Detecção de linhas (YOLO) ---
    line_model_path: Path
    yolo_conf: float
    yolo_iou: float
    yolo_imgsz: int | None
    dp_tolerance: float

    # --- Transcrição (TrOCR) ---
    htr_model_dir: Path
    htr_batch_size: int
    htr_max_length: int

    # --- Fila (modo paralelo) ---
    redis_url: str
    queue_prefix: str

    # --- RAG ---
    pgvector_url: str
    pgvector_collection: str
    embedding_model: str
    embedding_device: str
    ollama_model: str
    ollama_base_url: str
    rag_auto_ingest: bool

    @property
    def parallel(self) -> bool:
        return self.mode == "parallel"

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    root = _find_repo_root()
    _load_dotenv(root)

    data_dir = _path("HTR_DATA_DIR", root / "data")
    models_dir = data_dir / "models"

    mode = _env("HTR_MODE", "sequential").strip().lower()
    if mode not in {"sequential", "parallel"}:
        raise ValueError(f"HTR_MODE inválido: {mode!r} (use 'sequential' ou 'parallel')")

    imgsz = os.getenv("YOLO_IMGSZ")

    return Settings(
        root=root,
        data_dir=data_dir,
        mode=mode,
        inbox_dir=_path("HTR_INBOX_DIR", data_dir / "pipeline" / "inbox"),
        output_dir=_path("HTR_OUTPUT_DIR", data_dir / "pipeline" / "output"),
        device=_env("HTR_DEVICE", "auto"),
        line_model_path=_path(
            "LINE_MODEL_PATH",
            models_dir / "line_detection" / "extrator_linhas_v17" / "weights" / "best.pt",
        ),
        yolo_conf=_env_float("YOLO_CONF", 0.3),
        yolo_iou=_env_float("YOLO_IOU", 0.43),
        yolo_imgsz=int(imgsz) if imgsz else None,
        dp_tolerance=_env_float("DP_TOLERANCE", 0.005),
        htr_model_dir=_path("HTR_MODEL_DIR", models_dir / "transcription" / "current"),
        htr_batch_size=_env_int("HTR_BATCH_SIZE", 16),
        htr_max_length=_env_int("HTR_MAX_LENGTH", 128),
        redis_url=_env("REDIS_URL", "redis://localhost:6379/0"),
        queue_prefix=_env("HTR_QUEUE_PREFIX", "htr"),
        pgvector_url=_env(
            "PGVECTOR_URL", "postgresql+psycopg://postgres:postgres@localhost:5433/vectordb"
        ),
        pgvector_collection=_env("PGVECTOR_COLLECTION", "htr_documentos"),
        embedding_model=_env("EMBEDDING_MODEL", "intfloat/multilingual-e5-large"),
        embedding_device=_env("EMBEDDING_DEVICE", "cuda"),
        ollama_model=_env("OLLAMA_MODEL", "gemma4:12b"),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        rag_auto_ingest=_env_bool("RAG_AUTO_INGEST", False),
    )
