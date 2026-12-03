"""Fine-tuning do modelo de transcrição (TrOCR / VisionEncoderDecoder).

O dataset é uma pasta com images/ + labels.csv (file_name,text), como o que o
site exporta (data/datasets/transcription/ahp) ou o gerado por pagexml_to_lines.py.

O resultado vai para data/models/transcription/runs/<nome>. Para usar no
pipeline, aponte HTR_MODEL_DIR para essa pasta (ou copie para .../current).

Exemplo (o treino que gerou o modelo atual):
    python training/transcription/train_trocr.py \
        --dataset data/datasets/transcription/ahp \
        --base data/models/transcription/experiments/microsoft-handwriting/checkpoint-12885 \
        --name trocr_ahp_v2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from htr_common.config import get_settings

DEFAULT_PROCESSOR = "microsoft/trocr-base-handwritten"


class HTRDataset(Dataset):
    def __init__(self, images_dir: Path, df: pd.DataFrame, processor, max_target_length: int):
        self.images_dir = images_dir
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image_path = self.images_dir / row["file_name"]
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - pula imagem corrompida
            print(f"Erro ao abrir {image_path}: {exc}")
            return self[(idx + 1) % len(self)]

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        labels = self.tokenizer(
            row["text"], padding="max_length", max_length=self.max_target_length, truncation=True
        ).input_ids
        # Padding vira -100 para não entrar no cálculo da perda.
        labels = [tok if tok != self.tokenizer.pad_token_id else -100 for tok in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}


def configure_generation(model, tokenizer, max_length: int) -> None:
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    gen = model.generation_config
    gen.decoder_start_token_id = tokenizer.cls_token_id
    gen.pad_token_id = tokenizer.pad_token_id
    gen.eos_token_id = tokenizer.sep_token_id
    gen.early_stopping = True
    gen.no_repeat_ngram_size = 3
    gen.length_penalty = 2.0
    gen.max_length = max_length
    gen.num_beams = 4


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="Pasta com images/ e labels.csv")
    parser.add_argument("--base", required=True, help="Checkpoint local ou id do Hugging Face")
    parser.add_argument("--name", required=True, help="Nome do treino (pasta em data/models/transcription/runs)")
    parser.add_argument("--processor", default=DEFAULT_PROCESSOR, help="Processor/tokenizer base")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16, help="16 cabe numa RTX 3060 12 GB")
    parser.add_argument("--grad-accum", type=int, default=2, help="Batch efetivo = batch-size x grad-accum")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    import evaluate
    from transformers import (
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        TrOCRProcessor,
        VisionEncoderDecoderModel,
        default_data_collator,
    )

    output_dir = settings.data_dir / "models" / "transcription" / "runs" / args.name
    print(f"Carregando modelo base: {args.base}")
    model = VisionEncoderDecoderModel.from_pretrained(args.base, use_safetensors=True)
    processor = TrOCRProcessor.from_pretrained(args.processor)
    configure_generation(model, processor.tokenizer, args.max_length)

    df = pd.read_csv(args.dataset / "labels.csv", keep_default_na=False)
    df = df[df["text"].str.strip() != ""]
    train_df = df.sample(frac=1 - args.val_fraction, random_state=42)
    val_df = df.drop(train_df.index)
    images_dir = args.dataset / "images"
    train_ds = HTRDataset(images_dir, train_df, processor, args.max_length)
    val_ds = HTRDataset(images_dir, val_df, processor, args.max_length)
    print(f"Treino: {len(train_ds)} linhas | Validação: {len(val_ds)} linhas")

    cer_metric = evaluate.load("cer")

    def compute_metrics(pred) -> dict:
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        preds = processor.tokenizer.batch_decode(pred.predictions, skip_special_tokens=True)
        refs = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"cer": cer_metric.compute(predictions=preds, references=refs)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        predict_with_generate=True,
        generation_max_length=args.max_length,
        fp16=torch.cuda.is_available(),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=0.1,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        gradient_checkpointing=False,
        dataloader_num_workers=min(2, os.cpu_count() or 1),
        dataloader_pin_memory=True,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        processing_class=processor.tokenizer,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    trainer.train()

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Modelo salvo em {output_dir}. Para usar: HTR_MODEL_DIR={output_dir}")


if __name__ == "__main__":
    main()
