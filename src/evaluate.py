import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Adiciona src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import ApneaClassifier
from dataset_loader import DatasetLoader
from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor

def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """Plota matriz de confusão"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Apneia'],
                yticklabels=['Normal', 'Apneia'])
    plt.title('Matriz de Confusão')
    plt.ylabel('Verdadeiro')
    plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_training_history(history_path='results/training_history.csv', save_path='results/training_curves.png'):
    """Plota curvas de treinamento"""
    try:
        history = pd.read_csv(history_path)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(history['loss'], label='Treino', color='blue')
        ax1.plot(history['val_loss'], label='Validação', color='red')
        ax1.set_title('Loss durante Treinamento')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(history['accuracy'], label='Treino', color='blue')
        ax2.plot(history['val_accuracy'], label='Validação', color='red')
        ax2.set_title('Acurácia durante Treinamento')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Acurácia')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"ERRO ao plotar historico: {e}")

def evaluate_model():
    print("Iniciando avaliacao do modelo")
    print("=" * 50)
    
    # Verifica se modelo existe
    model_path = 'models/best_model.h5'
    if not os.path.exists(model_path):
        print("❌ Modelo não encontrado. Execute o treinamento primeiro.")
        return
    
    # Carrega dados de teste
    try:
        preprocessor = AudioPreprocessor()
        feature_extractor = FeatureExtractor()
        dataset_loader = DatasetLoader('data', preprocessor, feature_extractor)
        
        X, y = dataset_loader.load_processed_data('results/processed_data.pkl')
        X_train, X_val, X_test, y_train, y_val, y_test = dataset_loader.split_dataset(X, y)
        
        print(f"Dados carregados: {len(X_test)} amostras de teste")
        
    except Exception as e:
        print(f"ERRO ao carregar dados: {e}")
        return
    
    # Carrega modelo
    try:
        input_shape = (X_test.shape[1],)
        classifier = ApneaClassifier(input_shape)
        classifier.load_model(model_path)
        print("Modelo carregado com sucesso")
        
    except Exception as e:
        print(f"ERRO ao carregar modelo: {e}")
        return
    
    # Faz predicoes
    print("Fazendo predicoes...")
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)
    
    # Calcula metricas
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Exibe resultados
    print("\nRESULTADOS DA AVALIACAO:")
    print("-" * 30)
    print(f"Acuracia:  {metrics['accuracy']:.1%}")
    print(f"Precisao:  {metrics['precision']:.1%}")
    print(f"Recall:    {metrics['recall']:.1%}")
    print(f"F1-Score:  {metrics['f1_score']:.1%}")
    print(f"AUC-ROC:   {metrics['auc_roc']:.3f}")
    
    # Relatorio detalhado
    print("\nRELATORIO DETALHADO:")
    print("-" * 30)
    report = classification_report(y_test, y_pred, 
                                 target_names=['Normal', 'Apneia'],
                                 digits=3)
    print(report)
    
    # Salva métricas
    os.makedirs('results', exist_ok=True)
    
    # Salva métricas em JSON
    with open('results/evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Salva relatório completo
    with open('results/classification_report.txt', 'w') as f:
        f.write("RELATÓRIO DE AVALIAÇÃO - DETECÇÃO DE APNEIA DO SONO\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Acurácia:  {metrics['accuracy']:.1%}\n")
        f.write(f"Precisão:  {metrics['precision']:.1%}\n")
        f.write(f"Recall:    {metrics['recall']:.1%}\n")
        f.write(f"F1-Score:  {metrics['f1_score']:.1%}\n")
        f.write(f"AUC-ROC:   {metrics['auc_roc']:.3f}\n\n")
        f.write("RELATÓRIO DETALHADO:\n")
        f.write("-" * 30 + "\n")
        f.write(report)
    
    # Gera visualizacoes
    print("\nGerando visualizacoes...")
    plot_confusion_matrix(y_test, y_pred)
    plot_training_history()
    
    print("\nArquivos salvos:")
    print("   - results/evaluation_metrics.json")
    print("   - results/classification_report.txt")
    print("   - results/confusion_matrix.png")
    print("   - results/training_curves.png")
    
    print("\nAvaliacao concluida com sucesso!")
    
    return metrics

if __name__ == "__main__":
    evaluate_model()