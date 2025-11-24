#!/usr/bin/env python3
"""
Download do dataset real de apneia do Kaggle
"""

import os
import sys

def download_kaggle_dataset():
    print("DOWNLOAD DO DATASET REAL DE APNEIA")
    print("=" * 50)
    
    try:
        # Instala kagglehub se necessário
        try:
            import kagglehub
        except ImportError:
            print("Instalando kagglehub...")
            os.system("pip install kagglehub")
            import kagglehub
        
        print("Baixando dataset de audios de apneia do Kaggle...")
        print("Dataset: PSG Audio Apnea Audios")
        print("Fonte: bryandarquea/psg-audio-apnea-audios")
        
        # Download do dataset
        path = kagglehub.dataset_download("bryandarquea/psg-audio-apnea-audios")
        
        print(f"\nDataset baixado com sucesso!")
        print(f"Caminho: {path}")
        
        # Lista arquivos baixados
        print(f"\nArquivos no dataset:")
        for root, dirs, files in os.walk(path):
            for file in files:
                file_path = os.path.join(root, file)
                size_mb = os.path.getsize(file_path) / (1024*1024)
                print(f"  - {file} ({size_mb:.1f} MB)")
        
        return path
        
    except Exception as e:
        print(f"ERRO ao baixar dataset: {e}")
        print("\nAlternativas:")
        print("1. Verifique sua conexao com internet")
        print("2. Configure credenciais do Kaggle")
        print("3. Use dataset sintetico: python train.py")
        return None

def setup_kaggle_credentials():
    """Instrucoes para configurar credenciais do Kaggle"""
    print("\nCONFIGURACAO DO KAGGLE:")
    print("-" * 30)
    print("1. Acesse: https://www.kaggle.com/account")
    print("2. Clique em 'Create New API Token'")
    print("3. Baixe o arquivo kaggle.json")
    print("4. Coloque em:")
    print("   Windows: C:/Users/<username>/.kaggle/kaggle.json")
    print("   Linux/Mac: ~/.kaggle/kaggle.json")
    print("5. Execute novamente este script")

if __name__ == "__main__":
    dataset_path = download_kaggle_dataset()
    
    if dataset_path:
        print(f"\nPROXIMOS PASSOS:")
        print("1. Execute: python train_kaggle.py")
        print("2. Teste com: python inference.py --file <audio.wav>")
    else:
        setup_kaggle_credentials()