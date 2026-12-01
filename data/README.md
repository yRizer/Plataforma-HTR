# data/

Tudo aqui fica **fora do git** (só este README é versionado). Faça backup separado ou use DVC.

```
data/
├── datasets/
│   ├── transcription/
│   │   ├── ahp/              images/ + labels.csv exportados pelo site (extractDB.js)
│   │   └── treino_inicial/   Data/ (PAGE-XML + imagens, Zenodo) e Output/ (recortes)
│   └── line_detection/
│       ├── pagexml/          YOLO gerado do PAGE-XML do treino_inicial
│       ├── vgg_v1/           anotações VIA v1 (json/ + images/ + labels/)
│       └── vgg_v2/           anotações VIA v2 — usado no treino da v17
├── models/
│   ├── line_detection/extrator_linhas_v14..v17/weights/{best,last}.pt   (v17 = em uso)
│   └── transcription/
│       ├── current/                         modelo em uso pelo pipeline (HTR_MODEL_DIR)
│       ├── runs/trocr_ahp_2026-05/          checkpoints do treino que gerou o current (best = 300, CER 7,2%)
│       └── experiments/                     microsoft-handwriting, vit-bertimbau (treinos anteriores)
├── pipeline/
│   ├── inbox/     entrada (o site copia as páginas para cá)
│   ├── output/    saída por página — lida pelo site; NÃO apagar (as revisões do site apontam para estes recortes)
│   └── uploads/   arquivos recebidos pela API HTTP
├── samples/       PDFs e imagens de teste
└── experiments/   comparações visuais entre versões do YOLO
```

> Atenção: `treino_inicial/Output/labels.csv` foi sobrescrito em 26/05/2026 com o conteúdo do
> AHP (bug antigo do extractDB.js, já corrigido). Para recuperar os rótulos do Zenodo:
> `python training/transcription/pagexml_to_lines.py --input data/datasets/transcription/treino_inicial/Data --output <nova pasta>`
