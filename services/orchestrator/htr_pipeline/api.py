"""API HTTP do pipeline (para o site de transcrição e outros clientes).

Rotas:
    GET  /health                 modo atual e se o Redis responde (no modo paralelo)
    POST /jobs                   multipart com campo 'imagens' (imagens e/ou PDFs) -> {"jobId": ...}
    GET  /jobs/{job_id}          status, contadores, páginas e log do job
    GET  /pages                  páginas processadas com total de linhas
    GET  /pages/{page_id}        conteúdo do coordenadas.json + arquivos da página
    GET  /files/{page_id}/{arq}  arquivos de saída (recortes, imagem com polígonos, json)

Os nomes 'imagens' e 'jobId' seguem o que o site já usa em /api/processar.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from htr_common.config import get_settings
from htr_common.contract import LINE_EXT, LINE_PREFIX, PageOutput
from htr_pipeline.pipeline import ParallelPipeline, SequentialPipeline, build_pipeline, expand_inputs, new_job_id

settings = get_settings()
settings.output_dir.mkdir(parents=True, exist_ok=True)
uploads_dir = settings.data_dir / "pipeline" / "uploads"

app = FastAPI(title="HTR Pipeline", version="0.1.0")
app.mount("/files", StaticFiles(directory=str(settings.output_dir)), name="files")

pipeline = build_pipeline(settings)
# No modo sequencial a GPU atende um job por vez: os demais esperam nesta fila.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")


def _safe_name(name: str) -> str:
    return Path(name).name


@app.get("/health")
def health() -> dict:
    info = {"mode": settings.mode, "output_dir": str(settings.output_dir)}
    if isinstance(pipeline, ParallelPipeline):
        try:
            info["redis"] = pipeline.broker.ping()
        except Exception as exc:  # noqa: BLE001
            info["redis"] = f"indisponível: {exc}"
    return info


@app.post("/jobs")
async def create_job(imagens: list[UploadFile] = File(...)) -> dict:
    if not imagens:
        raise HTTPException(400, "Nenhuma imagem foi enviada.")

    job_id = new_job_id()
    job_dir = uploads_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for upload in imagens:
        target = job_dir / _safe_name(upload.filename or "arquivo")
        with open(target, "wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved.append(target)

    images = expand_inputs(saved, job_dir)
    if not images:
        raise HTTPException(400, "Nenhuma página válida nos arquivos enviados.")

    if isinstance(pipeline, SequentialPipeline):
        pipeline.jobs.create(job_id, [p.stem for p in images])
        _executor.submit(pipeline.run, job_id, images, settings.output_dir, lambda msg: pipeline.jobs.log(job_id, msg))
    else:
        pipeline.submit(job_id, images, settings.output_dir)

    return {"jobId": job_id, "pages": [p.stem for p in images], "message": "Processamento iniciado."}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = pipeline.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job não encontrado.")
    return job


@app.get("/pages")
def list_pages() -> list[dict]:
    pages = []
    for folder in sorted(p for p in settings.output_dir.iterdir() if p.is_dir()):
        lines = len(list(folder.glob(f"{LINE_PREFIX}*{LINE_EXT}")))
        pages.append({"page_id": folder.name, "lines": lines})
    return pages


@app.get("/pages/{page_id}")
def get_page(page_id: str) -> dict:
    page = PageOutput(settings.output_dir, _safe_name(page_id))
    if not page.dir.is_dir():
        raise HTTPException(404, "Página não encontrada.")
    return {
        "page_id": page.page_id,
        "files": sorted(p.name for p in page.dir.iterdir() if p.is_file()),
        "lines": {lid: asdict(rec) for lid, rec in page.read_records().items()},
    }
