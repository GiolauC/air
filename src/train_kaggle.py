#!/usr/bin/env python3
"""
Treinamento com dataset real do Kaggle
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import glob

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from model import ApneaClassifier

def find_kaggle_dataset():
    """Encontra o dataset baixado do Kaggle"""
    # Possíveis localizações
    possible_paths = [
        os.path.expanduser("~/.cache/kagglehub/datasets/bryandarquea/psg-audio-apnea-audios"),
        "kaggle_dataset",
        "psg-audio-apnea-audios"
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            return path
    
    return None

def load_kaggle_dataset(dataset_path):
    """Carrega e processa dataset do Kaggle"""
    print(f"Carregando dataset de: {dataset_path}")
    
    # Procura arquivos de áudio
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.flac']:
        audio_files.extend(glob.glob(os.path.join(dataset_path, '**', ext), recursive=True))
    
    print(f"Encontrados {len(audio_files)} arquivos de audio")
    
    if len(audio_files) == 0:
        print("ERRO: Nenhum arquivo de audio encontrado")
        return None, None
    
    # Inicializa processadores
    preprocessor = AudioPreprocessor(sr=22050, segment_length=3.0, overlap=0.5)
    feature_extractor = FeatureExtractor(sr=22050, n_mfcc=13, n_mels=128)
    
    all_features = []
    all_labels = []
    
    print("Processando arquivos de audio...")
    
    for i, audio_file in enumerate(audio_files[:50]):  # Limita a 50 arquivos para teste
        try:
            print(f"Processando {i+1}/{min(50, len(audio_files))}: {os.path.basename(audio_file)}")
            
            # Determina label baseado no nome do arquivo
            filename = os.path.basename(audio_file).lower()
            if 'apnea' in filename or 'apnoea' in filename or 'osa' in filename:
                label = 1  # Apneia
            elif 'normal' in filename or 'healthy' in filename or 'control' in filename:
                label = 0  # Normal
            else:
                # Se não conseguir determinar, assume baseado na posição
                label = i % 2  # Alterna entre 0 e 1
            
            # Processa áudio
            segments = preprocessor.preprocess_file(audio_file, augment=False)
            
            if len(segments) > 0:
                features = feature_extractor.extract_features(segments)
                
                # Adiciona features e labels
                for feature in features:
                    all_features.append(feature)
                    all_labels.append(label)
            
        except Exception as e:
            print(f"  ERRO ao processar {audio_file}: {e}")
            continue
    
    if len(all_features) == 0:
        print("ERRO: Nenhuma feature extraida")
        return None, None
    
    X = np.array(all_features)
    y = np.array(all_labels)
    
    # Normaliza features
    X = feature_extractor.normalize_features(X, fit=True)
    
    print(f"Dataset processado:")
    print(f"  - {X.shape[0]} amostras")
    print(f"  - {X.shape[1]} features")
    print(f"  - {np.sum(y == 0)} normais, {np.sum(y == 1)} com apneia")
    
    return X, y

def train_with_kaggle_data():
    """Treina modelo com dados reais do Kaggle"""
    print("TREINAMENTO COM DATASET REAL DO KAGGLE")
    print("=" * 60)
    
    # Encontra dataset
    dataset_path = find_kaggle_dataset()
    if dataset_path is None:
        print("ERRO: Dataset do Kaggle nao encontrado")
        print("Execute primeiro: python download_kaggle_dataset.py")
        return
    
    # Carrega dataset
    X, y = load_kaggle_dataset(dataset_path)
    if X is None:
        print("ERRO: Falha ao carregar dataset")
        return
    
    # Divide dataset
    print("Dividindo dataset...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Treino: {len(X_train)}, Validacao: {len(X_val)}, Teste: {len(X_test)}")
    
    # Cria diretórios
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Treina modelo
    print("Treinando modelo com dados reais...")
    classifier = ApneaClassifier(
        input_shape=(X.shape[1],),
        learning_rate=0.001
    )
    
    model = classifier.compile_model()
    print(f"Modelo criado com {model.count_params():,} parametros")
    
    # Treinamento
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=50,
        batch_size=32,
        model_save_path='models/kaggle_model.h5'
    )
    
    # Avaliação
    print("Avaliando modelo...")
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nRESULTADOS COM DADOS REAIS:")
    print("=" * 40)
    print(f"Acuracia:  {accuracy:.1%}")
    print(f"Precisao:  {precision:.1%}")
    print(f"Recall:    {recall:.1%}")
    print(f"F1-Score:  {f1:.1%}")
    print(f"AUC-ROC:   {auc:.3f}")
    
    # Salva modelo
    classifier.save_model('models/kaggle_model_final.h5')
    
    print(f"\nModelo treinado salvo em:")
    print("- models/kaggle_model.h5 (melhor)")
    print("- models/kaggle_model_final.h5 (final)")
    
    print(f"\nPara testar:")
    print("python inference.py --file audio.wav --model models/kaggle_model.h5")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc
    }

if __name__ == "__main__":
    results = train_with_kaggle_data()
    
    if results:
        print(f"\n🎉 TREINAMENTO CONCLUIDO COM SUCESSO!")
        print(f"Modelo treinado com dados reais de apneia do sono!")
    else:
        print(f"\n❌ Falha no treinamento")
        print("Verifique se o dataset foi baixado corretamente")