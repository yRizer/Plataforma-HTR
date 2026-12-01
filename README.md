# Plataforma HTR

Reconhecimento de texto manuscrito em documentos históricos: detecção de linhas (YOLO),
transcrição (TrOCR) e pesquisa no acervo transcrito (RAG com pgvector + Ollama).
Integra com o **Site Transcrição HTR** (revisão humana das linhas) — ver [docs/integracao-site.md](docs/integracao-site.md).

```
PDF/imagem ─► preprocessing ─► line_detection ─► transcription ─► data/pipeline/output ─► site (revisão)
                (CPU)            (YOLO, GPU)       (TrOCR, GPU)                              │
                                                                                            ▼
                                       rag (pgvector + Ollama) ◄── texto revisado ◄── db.json do site
```

## Estrutura

| Pasta | O que é |
|---|---|
| `libs/htr_common/` | Código compartilhado: configuração (`.env`), **contrato de saída** lido pelo site, geometria (recorte por polígono, ordenação de linhas), PAGE-XML, PDF, fila Redis e jobs |
| `services/preprocessing/` | PDF → imagens de página, binarização (CPU) |
| `services/line_detection/` | YOLO de segmentação: detecta, ordena e recorta as linhas |
| `services/transcription/` | TrOCR em lote + confiança por token |
| `services/orchestrator/` | `htr_pipeline`: executa o pipeline (sequencial ou paralelo) e expõe a API HTTP |
| `services/rag/` | Ingestão no pgvector (usando as revisões do site) e agente de pesquisa |
| `training/` | Geração de datasets e treino do YOLO e do TrOCR (jobs sob demanda, não serviços) |
| `data/` | Datasets, modelos, entrada/saída do pipeline (fora do git) — ver [data/README.md](data/README.md) |
| `_remover_fase2/` | Itens marcados para apagar depois da validação (fora do git) |

Cada serviço tem `pyproject.toml` e `Dockerfile` próprios e pode rodar sozinho.

## Instalação (devcontainer)

O devcontainer (`pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, container `htr-dev`) instala tudo
em modo editável (`requirements-dev.txt`) no Python do container, que é o mesmo que o site chama via
`docker exec`. As versões validadas de torch, transformers, ultralytics etc. ficam fixadas em
[constraints.txt](constraints.txt) e valem também para os Dockerfiles dos serviços. Fora do container:

```bash
pip install -r requirements-dev.txt
cp .env.example .env
```

## Uso

```bash
# Pipeline completo: tudo que estiver em data/pipeline/inbox -> data/pipeline/output
python -u -m htr_pipeline run
python -u -m htr_pipeline run data/samples/Ata.pdf     # arquivos específicos (PDF é convertido)

# Serviços isolados
python -m htr_preprocessing pdf2img doc.pdf --output data/pipeline/inbox [--dpi 360] [--binarize]
python -m htr_line_detection detect pagina.jpg
python -m htr_transcription read linha_recortada_001.png    # mostra confiança por token
python -m htr_transcription page data/pipeline/output/<pagina>

# API HTTP (para o site e outros clientes)
python -m htr_pipeline api          # http://localhost:8100/docs

# RAG
python -m htr_rag ingest-site       # páginas do pipeline + transcrições revisadas no site
python -m htr_rag search "câmara municipal"
python -m htr_rag chat
```

## Modo sequencial × paralelo

Controlado por `HTR_MODE` no `.env` (ou `--mode` no `run`). Os dois modos gravam **a mesma saída**.

- **`sequential`** (padrão): YOLO e TrOCR no mesmo processo; cada página é detectada e
  transcrita antes da próxima. Ideal para uma GPU (RTX 3060 12 GB).
- **`parallel`**: o orquestrador publica as páginas no Redis e dois workers independentes
  trabalham ao mesmo tempo:

  ```
  orquestrador ──pages──► line-detection-worker ──lines──► transcription-worker ──transcribed──► (rag-ingest)
  ```

  ```bash
  HTR_MODE=parallel docker compose --profile parallel up -d
  # ou, no devcontainer, em terminais separados:
  python -m htr_line_detection worker
  python -m htr_transcription worker
  HTR_MODE=parallel REDIS_URL=redis://localhost:6380/0 python -u -m htr_pipeline run
  ```

A fila usa **Redis Streams com consumer groups** em vez de polling: o worker de transcrição
fica bloqueado em `XREADGROUP` e acorda assim que o YOLO publica uma página. Cada mensagem
só sai da fila depois do `XACK`; se um worker cair, a mensagem é reassumida por outro.
As mensagens levam só caminhos no disco compartilhado (`data/`), nunca imagens.
O worker de transcrição lê várias páginas de uma vez (`HTR_PAGES_PER_READ`) para encher o lote da GPU.
Para escalar: `--scale transcription-worker=2` (quando houver VRAM/GPU para isso).

## Treino

```bash
# YOLO (linhas)
python training/line_detection/via_to_yolo.py --dataset data/datasets/line_detection/vgg_v2
python training/line_detection/train.py --data training/line_detection/configs/vgg_v2.yaml \
    --base data/models/line_detection/extrator_linhas_v17/weights/best.pt --name extrator_linhas_v18

# TrOCR (texto) — dataset exportado pelo site (botão "Extrair DB") em data/datasets/transcription/ahp
python training/transcription/train_trocr.py --dataset data/datasets/transcription/ahp \
    --base data/models/transcription/current --name trocr_ahp_v2
```

Os modelos treinados vão para `data/models/...`; para usar, aponte `LINE_MODEL_PATH` / `HTR_MODEL_DIR` no `.env`.

## Docker Compose

| Comando | Sobe |
|---|---|
| `docker compose up -d pipeline-api` | API em modo sequencial (porta 8100) |
| `HTR_MODE=parallel docker compose --profile parallel up -d` | API + Redis + workers |
| `docker compose --profile rag up -d` | pgvector (5433) + Ollama (11434) |
| `docker compose --profile tools run --rm preprocessing pdf2img ...` | pré-processamento avulso |
