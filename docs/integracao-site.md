# Integração com o Site Transcrição HTR

O site (`../Site Transcrição HTR`) e esta plataforma conversam por **três pontos**. Os nomes
de pasta e arquivo abaixo são o contrato: estão definidos em
`libs/htr_common/htr_common/contract.py` e, se mudarem, precisam mudar nos dois projetos.

## 1. Processar documentos (site → pipeline)

Hoje (`backend/server.js`, rota `POST /api/processar`):

1. o site converte PDFs em JPG e copia as páginas para `data/pipeline/inbox` dentro do container `htr-dev`;
2. executa `docker exec htr-dev python -u -m htr_pipeline run` (substituiu o `teste_YOLO.py`);
3. o comando respeita `HTR_MODE`: no modo paralelo ele publica na fila e espera os workers
   terminarem, repassando o log — para o site nada muda.

Variável no site: `HTR_CONTAINER` (padrão `htr-dev`, o nome fixo do devcontainer).

**Próximo passo sugerido:** trocar o `docker exec` pela API HTTP do orquestrador
(`python -m htr_pipeline api`, porta 8100), que aceita o mesmo upload:

| Site hoje | API do pipeline |
|---|---|
| `POST /api/processar` (campo `imagens`) | `POST /jobs` (campo `imagens`) → `{ jobId }` |
| `GET /api/job/:id` | `GET /jobs/{jobId}` → `status`, `log`, `pages`, contadores |
| `docker exec ... find/cat` em `resultado_final` | `GET /pages`, `GET /pages/{page_id}`, `GET /files/{page_id}/{arquivo}` |

Isso elimina o `docker exec`, o ID de container fixo e permite rodar o pipeline em outra máquina.

## 2. Ler resultados (pipeline → site)

Uma pasta por página em `data/pipeline/output/<pagina>/`:

| Arquivo | Conteúdo |
|---|---|
| `resultado_visual_poligonos.jpg` | página com os polígonos desenhados |
| `linha_recortada_NNN.png` | recorte de cada linha, em ordem de leitura |
| `coordenadas.json` | `{ "linha_recortada_001": { coordenadas_globais_dp, texto_previsto, confianca_frase, detalhes_tokens[{token, prob}] } }` |

O `coordenadas.json` é gravado de forma atômica; no modo paralelo ele aparece primeiro com
`texto_previsto` vazio (logo após o YOLO) e é completado pelo worker de transcrição.

As revisões ficam no `db.json` do site com a chave `"<pagina>/linha_recortada_NNN.png"`.
Por isso **não reprocesse nem apague páginas já revisadas**: reprocessar gera novos recortes e
a numeração pode mudar.

## 3. Devolver revisões (site → treino e RAG)

- **Treino:** o botão "Extrair DB" (`backend/extractDB.js`) copia as linhas revisadas para
  `data/datasets/transcription/ahp/{images,labels.csv}`. Agora ele **mescla** com o
  `labels.csv` existente (antes regravava só os itens novos e perdia os anteriores).
- **RAG:** `python -m htr_rag ingest-site` monta o texto de cada página usando a revisão do
  site quando existe e o texto previsto quando não existe; reingerir uma página substitui
  os chunks antigos. O caminho do `db.json` vem de `SITE_DB_PATH`.
