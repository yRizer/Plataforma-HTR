import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import (
    EarlyStoppingCallback,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    TrOCRProcessor,
)
import evaluate

# --- 1. CONFIGURAÇÕES (O Painel de Controle) ---
# Caminhos
DATA_DIR = r"Training Data/Datasets/Treino AHP/Output/images"  # Onde estão as imagens recortadas
LABEL_FILE = r"Training Data/Datasets/Treino AHP/Output/labels.csv" # O CSV com a transcrição
OUTPUT_DIR = r"/workspaces/Transcrição HTR/models"

CHECKPOINT_DIR = r"/workspaces/Transcrição HTR/models/Microsoft-Handwriting/checkpoint-12885" # Checkpoint do ultimo treino (se quiser retomar)

# Definição do Híbrido
# ENCODER_ID = "google/vit-base-patch16-224"       # Olhos (Visão)
# DECODER_ID = "neuralmind/bert-base-portuguese-cased" # Cérebro (Português)

# Modelo pré-treinado da Microsoft
MODEL_ID = "microsoft/trocr-base-handwritten"

# Hiperparâmetros (Ajustados para RTX 3060 12GB)
BATCH_SIZE = 16
GRADIENT_ACCUMULATION = 2  # 8 * 2 = 16 (Batch efetivo)
LEARNING_RATE = 1e-5       # Velocidade de aprendizado (muito baixo para estabilidade, mas pode ser aumentado para 2e-5 se tiver mais confiança)
EPOCHS = 20                 # Quantas vezes ele vai ler o dataset inteiro
MAX_LENGTH = 128           # Tamanho máximo da sequência de saída (texto gerado)
# -----------------------------------------------

# --- 2. PREPARAÇÃO DOS DADOS (O Garçom) ---

class HTRDataset(Dataset):
    def __init__(self, root_dir, df, processor, tokenizer, max_target_length=64):
        self.root_dir = root_dir
        self.df = df
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # 1. Pega o nome do arquivo e o texto real
        file_name = self.df.iloc[idx]['file_name']
        text = self.df.iloc[idx]['text']
        
        # 2. Abre e prepara a imagem (Visão)
        image_path = os.path.join(self.root_dir, file_name)
        try:
            image = Image.open(image_path).convert("RGB")
            # O processor transforma a imagem em números (tensores) normalizados
            pixel_values = self.processor(image, return_tensors="pt").pixel_values
        except Exception as e:
            print(f"Erro ao abrir {image_path}: {e}")
            return self.__getitem__((idx + 1) % len(self.df)) # Pula para a próxima se der erro

        # 3. Prepara o texto (Linguagem)
        # O tokenizer transforma "Casa" em números [102, 345, 12, ...]
        labels = self.tokenizer(
            text, 
            padding="max_length", 
            max_length=self.max_target_length,
            truncation=True
        ).input_ids

        # Truque do Hugging Face: Substituir o padding (0) por -100
        # Isso diz pro modelo: "Não perca tempo calculando erro em cima de espaço vazio"
        labels = [l if l != self.tokenizer.pad_token_id else -100 for l in labels]

        return {
            "pixel_values": pixel_values.squeeze(), # Remove dimensão extra
            "labels": torch.tensor(labels)
        }

# --- 3. MÉTRICA DE AVALIAÇÃO (O Professor) ---
cer_metric = evaluate.load("cer") # <--- Carrega do evaluate

def compute_metrics(pred):
    labels_ids = pred.label_ids
    pred_ids = pred.predictions

    # Decodifica os números de volta para texto
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    
    # Arruma os labels (tira o -100)
    labels_ids[labels_ids == -100] = processor.tokenizer.pad_token_id
    label_str = processor.tokenizer.batch_decode(labels_ids, skip_special_tokens=True)

    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}

# --- 4. FLUXO PRINCIPAL (O Motor) ---
if __name__ == "__main__":
    
    if os.path.exists(CHECKPOINT_DIR):
        print(f"Carregando TrOCR treinado de: {CHECKPOINT_DIR}")
        model = VisionEncoderDecoderModel.from_pretrained(CHECKPOINT_DIR, use_safetensors=True)
        
        # O processador estático nós puxamos do original para evitar o erro de falta de JSON
        processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    else:
        print("Criando TrOCR base da Microsoft...")
        model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID, use_safetensors=True)
        processor = TrOCRProcessor.from_pretrained(MODEL_ID)

    # Configurações Críticas para o BERT funcionar como GPT (Geração)
    # O BERT original só sabe preencher lacunas, aqui ensinamos ele a escrever frases.
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    
    # Parâmetros de Geração (Beam Search para melhor qualidade)
    model.generation_config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id
    model.generation_config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.early_stopping = True
    model.generation_config.no_repeat_ngram_size = 3
    model.generation_config.length_penalty = 2.0
    model.generation_config.max_length = MAX_LENGTH
    model.generation_config.num_beams = 4

    print("--- 2. Carregando Dados ---")
    df = pd.read_csv(LABEL_FILE, keep_default_na=False)
    # Remove linhas sem texto (NaN) para não quebrar o treino
    df = df.dropna().reset_index(drop=True)
    
    # Divisão 90% Treino / 10% Validação
    train_df = df.sample(frac=0.9, random_state=42)
    val_df = df.drop(train_df.index)

    train_dataset = HTRDataset(DATA_DIR, train_df, processor, processor.tokenizer)
    eval_dataset = HTRDataset(DATA_DIR, val_df, processor, processor.tokenizer)
    
    print(f"Treino: {len(train_dataset)} linhas | Validação: {len(eval_dataset)} linhas")

    print("--- 3. Configurando Treinamento ---")
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        
        # AUMENTO DE CARGA: Dobramos de 8 para 16
        per_device_train_batch_size=BATCH_SIZE,  
        per_device_eval_batch_size=BATCH_SIZE,   
        
        predict_with_generate=True,
        fp16=True, 
        
        # MANTER O GRADIENT ACCUMULATION?
        # Com Batch 16 real, podemos baixar o accumulation para 1 (Total = 16)
        # Ou manter 2 para simular um batch gigante de 32 (Total = 32).
        # Recomendação: Mantenha 2 para ter um "Batch Efetivo" de 32 (muito estável).
        gradient_accumulation_steps=2,
        
        learning_rate=LEARNING_RATE,
        num_train_epochs=EPOCHS,
        warmup_ratio=0.1,
        
        logging_steps=100, # Log mais frequente para ver a velocidade
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,    # Carrega o melhor modelo baseado na métrica
        metric_for_best_model="cer",
        greater_is_better=False,
        generation_max_length=MAX_LENGTH,
        
        # --- AS MUDANÇAS CRÍTICAS ---
        gradient_checkpointing=False,  # <--- DESLIGADO: Troca RAM livre por Velocidade
        dataloader_num_workers=2,      # <--- CPU trabalha mais rápido para alimentar a GPU
        dataloader_pin_memory=True
    )

    trainer = Seq2SeqTrainer(
        model=model,
        processing_class=processor.tokenizer,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    print("--- 4. INICIANDO TREINO (Pode demorar algumas horas) ---")
    trainer.train()

    print("--- 5. Salvando Modelo Final ---")
    model.save_pretrained(OUTPUT_DIR)
    processor.tokenizer.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Modelo salvo em: {OUTPUT_DIR}")