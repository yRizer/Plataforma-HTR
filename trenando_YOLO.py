from ultralytics import YOLO

def main():
    print("🚀 Iniciando o treinamento do YOLO26 para o Arquivo Histórico...")

    # 1. Carrega o modelo base (Usaremos o 'm' de Medium, excelente custo-benefício)
    model = YOLO("runs/segment/extrator_linhas_v15/weights/best.pt") # <-- Substitua pelo caminho do seu modelo pré-treinado

    # 2. Configura e inicia o treinamento
    resultados = model.train(
        data="dataset_linhas.yaml", # Aponta para o arquivo que criamos acima
        epochs=100,                 # 100 épocas é um ótimo começo para segmentação
        imgsz=1024,                 # Resolução alta para não borrar caligrafia pequena
        batch=2,                    # Otimizado para 12GB de VRAM
        device=0,                   # Força o uso da GPU principal
        workers=4,                  # Processamento paralelo na CPU para alimentar a GPU
        patience=20,                # Se o modelo parar de melhorar por 20 épocas, ele encerra cedo
        name="extrator_linhas_v1",  # Nome da pasta onde os pesos serão salvos
        amp=True                    # Mixed Precision (Acelera o treino na placa de vídeo)
    )

    print("✅ Treinamento finalizado! Os pesos foram salvos na pasta 'runs/segment/extrator_linhas_v1/weights/best.pt'")

if __name__ == '__main__':
    main()