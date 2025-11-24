import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import json

# Adiciona src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from dataset_loader import DatasetLoader
from model import ApneaClassifier

def main():
    print("Iniciando treinamento do modelo de deteccao de apneia do sono")
    print("=" * 60)
    
    # Configurações
    config = {
        'sr': 22050,
        'segment_length': 3.0,
        'overlap': 0.5,
        'n_mfcc': 13,
        'n_mels': 128,
        'learning_rate': 0.001,
        'epochs': 50,
        'batch_size': 32,
        'n_samples': 2000  # Para dataset sintético
    }
    
    # Cria diretórios se não existirem
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Inicializa componentes
    print("Inicializando componentes...")
    preprocessor = AudioPreprocessor(
        sr=config['sr'],
        segment_length=config['segment_length'],
        overlap=config['overlap']
    )
    
    feature_extractor = FeatureExtractor(
        sr=config['sr'],
        n_mfcc=config['n_mfcc'],
        n_mels=config['n_mels']
    )
    
    dataset_loader = DatasetLoader(
        data_dir='data',  # Diretório onde estariam os arquivos de áudio
        preprocessor=preprocessor,
        feature_extractor=feature_extractor
    )
    
    # Carrega ou cria dataset
    print("Carregando dataset...")
    try:
        # Tenta carregar dataset real (se existir)
        X, y = dataset_loader.load_processed_data('results/processed_data.pkl')
        print("Dataset carregado do arquivo processado")
    except:
        # Cria dataset sintetico para demonstracao
        print("Criando dataset sintetico para demonstracao...")
        X, y = dataset_loader.create_synthetic_dataset(n_samples=config['n_samples'])
        
        # Normaliza features
        X = feature_extractor.normalize_features(X, fit=True)
        
        # Salva dataset processado
        dataset_loader.save_processed_data((X, y), 'results/processed_data.pkl')
        print("Dataset sintetico criado e salvo")
    
    # Informacoes do dataset
    dataset_info = dataset_loader.get_dataset_info(X, y)
    print(f"Dataset Info:")
    print(f"   - Amostras: {dataset_info['n_samples']}")
    print(f"   - Features: {dataset_info['n_features']}")
    print(f"   - Normal: {dataset_info['n_normal']}")
    print(f"   - Apneia: {dataset_info['n_apneia']}")
    print(f"   - Balanceamento: {dataset_info['class_balance']:.2%}")
    
    # Divide dataset
    print("Dividindo dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = dataset_loader.split_dataset(X, y)
    
    print(f"   - Treino: {len(X_train)} amostras")
    print(f"   - Validacao: {len(X_val)} amostras")
    print(f"   - Teste: {len(X_test)} amostras")
    
    # Inicializa modelo
    print("Construindo modelo...")
    input_shape = (X_train.shape[1],)
    classifier = ApneaClassifier(
        input_shape=input_shape,
        learning_rate=config['learning_rate']
    )
    
    model = classifier.compile_model()
    print("Modelo construido com sucesso")
    print(f"   - Parametros: {model.count_params():,}")
    
    # Treina modelo
    print("Iniciando treinamento...")
    start_time = datetime.now()
    
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_save_path='models/best_model.h5'
    )
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    
    print(f"Treinamento concluido em {training_time:.1f}s")
    
    # Salva histórico de treinamento
    history_df = pd.DataFrame(history)
    history_df.to_csv('results/training_history.csv', index=False)
    
    # Salva configurações e resultados
    results = {
        'config': config,
        'dataset_info': dataset_info,
        'training_time': training_time,
        'final_metrics': {
            'train_loss': float(history['loss'][-1]),
            'train_accuracy': float(history['accuracy'][-1]),
            'val_loss': float(history['val_loss'][-1]),
            'val_accuracy': float(history['val_accuracy'][-1])
        },
        'timestamp': datetime.now().isoformat()
    }
    
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Salva modelo final
    classifier.save_model('models/final_model.h5')
    
    print("Resultados salvos:")
    print("   - models/best_model.h5")
    print("   - models/final_model.h5")
    print("   - results/training_history.csv")
    print("   - results/training_results.json")
    print("   - results/processed_data.pkl")
    
    print("\nTreinamento finalizado com sucesso!")
    print(f"Acuracia final: {results['final_metrics']['val_accuracy']:.1%}")

if __name__ == "__main__":
    main()