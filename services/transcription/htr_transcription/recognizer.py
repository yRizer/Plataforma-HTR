"""Reconhecimento de texto em recortes de linha (VisionEncoderDecoder / TrOCR)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from htr_common.contract import TokenProb

log = logging.getLogger(__name__)


@dataclass
class Prediction:
    text: str
    confidence: float
    tokens: list[TokenProb] = field(default_factory=list)


class LineRecognizer:
    """Carrega o modelo uma vez e transcreve linhas em lotes."""

    def __init__(self, model_dir: Path | str, device: str = "cpu", batch_size: int = 16, max_length: int = 128):
        import torch
        from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel

        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(f"Modelo HTR não encontrado: {model_dir}")
        log.info("Carregando modelo HTR de %s em %s", model_dir, device)
        self.torch = torch
        self.device = torch.device(device)
        self.model = VisionEncoderDecoderModel.from_pretrained(str(model_dir), use_safetensors=True)
        self.model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.processor = ViTImageProcessor.from_pretrained(str(model_dir))
        self.batch_size = batch_size
        self.max_length = max_length
        self._stop_ids = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}

    @classmethod
    def from_settings(cls, settings) -> "LineRecognizer":
        return cls(
            settings.htr_model_dir,
            device=settings.resolved_device(),
            batch_size=settings.htr_batch_size,
            max_length=settings.htr_max_length,
        )

    def recognize(self, images: list[Image.Image]) -> list[Prediction]:
        predictions: list[Prediction] = []
        for start in range(0, len(images), self.batch_size):
            predictions.extend(self._recognize_batch(images[start : start + self.batch_size]))
        return predictions

    def recognize_paths(self, paths: list[Path]) -> list[Prediction]:
        return self.recognize([Image.open(p).convert("RGB") for p in paths])

    def _recognize_batch(self, images: list[Image.Image]) -> list[Prediction]:
        torch = self.torch
        pixel_values = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                pixel_values,
                max_length=self.max_length,
                return_dict_in_generate=True,
                output_scores=True,
            )
            # Funciona tanto para greedy quanto para beam search (o modelo atual usa num_beams=4).
            beam_indices = getattr(out, "beam_indices", None)
            transition = self.model.compute_transition_scores(
                out.sequences, out.scores, beam_indices, normalize_logits=beam_indices is None
            )

        # Em encoder-decoder a sequência começa com o decoder_start_token.
        generated = out.sequences[:, 1:]
        results = []
        for seq, full_seq, scores in zip(generated, out.sequences, transition):
            tokens: list[TokenProb] = []
            log_probs: list[float] = []
            for token_id, score in zip(seq.tolist(), scores.tolist()):
                if token_id in self._stop_ids:
                    break
                piece = self.tokenizer.decode([token_id], skip_special_tokens=True)
                if not piece:
                    continue
                tokens.append(TokenProb(token=piece, prob=math.exp(score)))
                log_probs.append(score)
            confidence = math.exp(sum(log_probs) / len(log_probs)) if log_probs else 0.0
            text = self.tokenizer.decode(full_seq, skip_special_tokens=True)
            results.append(Prediction(text=text, confidence=confidence, tokens=tokens))
        return results
