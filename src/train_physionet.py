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

def train_with_physionet_data():
    """Treina modelo usando dados reais do PhysioNet"""
    
    print("🩺 TREINAMENTO COM DADOS PHYSIONET")
    print("=" * 60)
    
    # Verifica se dados do PhysioNet existem
    physionet_index = 'physionet_data/audio_index.csv'
    
    if not os.path.exists(physionet_index):
        print("❌ Dados do PhysioNet não encontrados!")
        print("Execute primeiro: python download_physionet.py")
        return
    
    # Configurações
    config = {
        'sr': 22050,
        'segment_length': 3.0,
        'overlap': 0.5,
        'n_mfcc': 13,
        'n_mels': 128,
        'learning_rate': 0.0005,  # Menor para dados reais
        'epochs': 100,
        'batch_size': 16,  # Menor para dados reais
        'use_augmentation': True
    }
    
    # Cria diretórios
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    print("📊 Carregando dados do PhysioNet...")
    
    # Inicializa componentes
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
    
    # Carrega índice de arquivos
    df_index = pd.read_csv(physionet_index)
    print(f"   📁 Encontrados {len(df_index)} arquivos de áudio")
    
    # Processa arquivos de áudio
    all_features = []
    all_labels = []
    
    print("🔄 Processando arquivos de áudio...")
    
    for idx, row in df_index.iterrows():
        audio_path = row['full_path']
        label = row['label']
        
        print(f"   📄 Processando {idx+1}/{len(df_index)}: {os.path.basename(audio_path)}")
        
        try:
            # Pré-processamento com augmentation
            segments = preprocessor.preprocess_file(
                audio_path, 
                augment=config['use_augmentation']
            )
            
            if len(segments) > 0:
                # Extração de features
                features = feature_extractor.extract_features(segments)
                
                # Adiciona features e labels
                all_features.extend(features)
                all_labels.extend([label] * len(features))
                
                print(f"      ✅ {len(segments)} segmentos extraídos")
            else:
                print(f"      ⚠️  Nenhum segmento válido")
                
        except Exception as e:
            print(f"      ❌ Erro: {e}")
    
    if len(all_features) == 0:
        print("❌ Nenhuma feature extraída! Verifique os arquivos de áudio.")
        return
    
    # Converte para arrays numpy
    X = np.array(all_features)
    y = np.array(all_labels)
    
    print(f"\n📊 Dataset processado:")
    print(f"   - Total de segmentos: {len(X)}")
    print(f"   - Features por segmento: {X.shape[1]}")
    print(f"   - Segmentos normais: {np.sum(y == 0)}")
    print(f"   - Segmentos com apneia: {np.sum(y == 1)}")
    print(f"   - Balanceamento: {np.mean(y):.1%}")
    
    # Normaliza features
    print("🔧 Normalizando features...")
    X = feature_extractor.normalize_features(X, fit=True)
    
    # Salva dataset processado
    dataset_loader = DatasetLoader('physionet_data/audio', preprocessor, feature_extractor)
    dataset_loader.save_processed_data((X, y), 'results/physionet_processed_data.pkl')
    
    # Divide dataset
    print("📊 Dividindo dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = dataset_loader.split_dataset(X, y)
    
    print(f"   - Treino: {len(X_train)} segmentos")
    print(f"   - Validação: {len(X_val)} segmentos")
    print(f"   - Teste: {len(X_test)} segmentos")
    
    # Inicializa modelo
    print("🧠 Construindo modelo...")
    input_shape = (X_train.shape[1],)
    classifier = ApneaClassifier(
        input_shape=input_shape,
        learning_rate=config['learning_rate']
    )
    
    model = classifier.compile_model()
    print(f"   ✅ Modelo construído: {model.count_params():,} parâmetros")
    
    # Treina modelo
    print("🚀 Iniciando treinamento...")
    start_time = datetime.now()
    
    history = classifier.train(
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_save_path='models/physionet_best_model.h5'
    )
    
    end_time = datetime.now()
    training_time = (end_time - start_time).total_seconds()
    
    print(f"✅ Treinamento concluído em {training_time:.1f}s")
    
    # Avalia no conjunto de teste
    print("📊 Avaliando modelo...")
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)
    
    test_metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_pred_proba)
    }
    
    print("📈 MÉTRICAS DE TESTE:")
    print(f"   - Acurácia:  {test_metrics['accuracy']:.1%}")
    print(f"   - Precisão:  {test_metrics['precision']:.1%}")
    print(f"   - Recall:    {test_metrics['recall']:.1%}")
    print(f"   - F1-Score:  {test_metrics['f1_score']:.1%}")
    print(f"   - AUC-ROC:   {test_metrics['auc_roc']:.3f}")
    
    # Salva histórico e resultados
    history_df = pd.DataFrame(history)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    history_df.to_csv(f'results/physionet_training_history_{timestamp}.csv', index=False)
    
    # Salva configurações e resultados
    results = {
        'config': config,
        'dataset_info': {
            'n_samples': len(X),
            'n_features': X.shape[1],
            'n_normal': int(np.sum(y == 0)),
            'n_apneia': int(np.sum(y == 1)),
            'class_balance': float(np.mean(y)),
            'source': 'physionet_sleep_edf'
        },
        'training_time': training_time,
        'final_metrics': {
            'train_loss': float(history['loss'][-1]),
            'train_accuracy': float(history['accuracy'][-1]),
            'val_loss': float(history['val_loss'][-1]),
            'val_accuracy': float(history['val_accuracy'][-1])
        },
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'timestamp': datetime.now().isoformat()
    }
    
    with open(f'results/physionet_training_results_{timestamp}.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Salva modelo final
    classifier.save_model('models/physionet_final_model.h5')
    
    print("\n💾 Arquivos salvos:")
    print("   - models/physionet_best_model.h5")
    print("   - models/physionet_final_model.h5")
    print(f"   - results/physionet_training_history_{timestamp}.csv")
    print(f"   - results/physionet_training_results_{timestamp}.json")
    print("   - results/physionet_processed_data.pkl")
    
    print("\n🎉 TREINAMENTO COM DADOS PHYSIONET CONCLUÍDO!")
    print("=" * 60)
    print("📊 RESUMO:")
    print(f"   🎯 Acurácia final: {test_metrics['accuracy']:.1%}")
    print(f"   🎯 F1-Score: {test_metrics['f1_score']:.1%}")
    print(f"   🎯 AUC-ROC: {test_metrics['auc_roc']:.3f}")
    print("\n🧪 Para testar o modelo:")
    print("   python inference.py --file seu_audio.wav --model models/physionet_best_model.h5")
    
    return results

if __name__ == "__main__":
    train_with_physionet_data()