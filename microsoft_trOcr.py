from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

def custom_collate(batch):
    """Função para padronizar tamanhos de tensores em um batch"""
    # batch é uma lista de dicionários: [{"pixel_values": tensor, "labels": tensor}, ...]
    
    # Separar pixel_values e labels
    pixel_values_list = [item["pixel_values"] for item in batch]
    labels_list = [item["labels"] for item in batch]
    
    # Usar pad_sequence para padronizar o comprimento dos labels
    # Adiciona dimensão se necessário
    labels_padded = pad_sequence(
        [labels.view(-1) if labels.dim() > 1 else labels for labels in labels_list],
        batch_first=True,
        padding_value=-100  # -100 é ignorado na loss do modelo
    )
    
    # Stack pixel_values (geralmente têm tamanho fixo)
    pixel_values_stacked = torch.stack(pixel_values_list)
    
    return {
        "pixel_values": pixel_values_stacked,
        "labels": labels_padded
    }

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 1. Carregar modelo e processador
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten').to(device)

# 2. Configurar tokens
model.config.decoder_start_token_id = processor.tokenizer.eos_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id

# 3. Criar Dataset customizado
class HandwritingDataset(Dataset):
    def __init__(self, image_paths, texts, processor):
        self.image_paths = image_paths
        self.texts = texts
        self.processor = processor
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        text = self.texts[idx]
        
        # Processar imagem e texto
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        labels = self.processor.tokenizer(text, return_tensors="pt").input_ids
        
        return {
            "pixel_values": pixel_values.squeeze(),
            "labels": labels.squeeze()
        }

# 4. Preparar dados
image_paths = ["/workspaces/Transcrição HTR/image1.png", "/workspaces/Transcrição HTR/image2.png"]  # múltiplas imagens
texts = [f"This is a handwritten example writte as good as you can.", f"Dear user, Handwrytten users robotic handwriting machines that use an actual pen to write your message. The results are virtually indistinguishable from actual handwriting. Try it today! The Robot"]  # textos correspondentes

train_dataset = HandwritingDataset(image_paths, texts, processor)
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=custom_collate)

# 5. Configurar treinamento
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
num_epochs = 300

# 6. Loop de treinamento
model.train()
for epoch in range(num_epochs):
    total_loss = 0
    
    for batch_idx, batch in enumerate(train_dataloader):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {loss.item():.8f}")
    
    avg_loss = total_loss / len(train_dataloader)
    print(f"Epoch {epoch+1} - Perda média: {avg_loss:.8f}")

# 7. Salvar modelo treinado
# model.save_pretrained("./trocr-fine-tuned")
# processor.save_pretrained("./trocr-fine-tuned")

# Gerar o texto a partir da imagem
pixel_values = processor(Image.open("/workspaces/Transcrição HTR/image.png").convert("RGB"), return_tensors="pt").pixel_values.to(device)
generated_ids = model.generate(pixel_values)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("Texto extraído:", generated_text)

