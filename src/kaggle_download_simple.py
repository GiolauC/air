#!/usr/bin/env python3
"""
Download simples do dataset Kaggle
"""

import os
import requests
import zipfile

def download_kaggle_manual():
    """Download manual do dataset"""
    print("DOWNLOAD MANUAL DO DATASET KAGGLE")
    print("=" * 50)
    
    # Cria diretório
    dataset_dir = "kaggle_dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    
    print("Para baixar o dataset manualmente:")
    print("1. Acesse: https://www.kaggle.com/datasets/bryandarquea/psg-audio-apnea-audios")
    print("2. Clique em 'Download' (precisa estar logado)")
    print("3. Extraia o arquivo na pasta: kaggle_dataset/")
    print("4. Execute: python train_kaggle_final.py")
    
    # Cria arquivos de exemplo para demonstração
    print("\nCriando arquivos de exemplo para demonstração...")
    
    # Simula estrutura do dataset
    example_files = [
        "normal_01.wav",
        "normal_02.wav", 
        "apnea_01.wav",
        "apnea_02.wav",
        "osa_01.wav"
    ]
    
    for filename in example_files:
        filepath = os.path.join(dataset_dir, filename)
        with open(filepath, 'w') as f:
            f.write(f"# Placeholder para {filename}\n")
    
    print(f"Arquivos de exemplo criados em: {dataset_dir}/")
    return dataset_dir

if __name__ == "__main__":
    download_kaggle_manual()