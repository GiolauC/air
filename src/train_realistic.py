#!/usr/bin/env python3
"""
Treina modelo com dados mais realistas
"""

import os
import sys
import numpy as np
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from model import ApneaClassifier

def create_realistic_dataset(n_samples=1000):
    """Cria dataset mais realista"""
    print("Criando dataset realista...")
    
    np.random.seed(42)
    n_features = 145
    
    # Dados NORMAIS - respiração regular
    normal_samples = []
    for i in range(n_samples//2):
        # Padrão regular com pequenas variações
        base = np.random.normal(0, 0.5, n_features)
        # MFCCs mais estáveis
        base[:13] = np.random.normal(0, 0.3, 13)
        # ZCR consistente
        base[-4] = np.random.normal(0.15, 0.02)
        # Energia estável
        base[-3] = np.random.normal(0.3, 0.05)
        normal_samples.append(base)
    
    # Dados APNEIA - pausas e irregularidades
    apneia_samples = []
    for i in range(n_samples//2):
        # Padrão irregular com pausas
        base = np.random.normal(0, 1.2, n_features)
        # MFCCs mais variáveis
        base[:13] = np.random.normal(0.2, 0.8, 13)
        # ZCR muito baixo (pausas)
        base[-4] = np.random.normal(0.05, 0.03)
        # Energia baixa
        base[-3] = np.random.normal(0.1, 0.08)
        apneia_samples.append(base)
    
    X = np.vstack([normal_samples, apneia_samples])
    y = np.hstack([np.zeros(n_samples//2), np.ones(n_samples//2)])
    
    # Embaralha
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]

def main():
    print("Treinamento com dados realistas")
    print("=" * 50)
    
    # Cria diretórios
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Cria dataset realista
    X, y = create_realistic_dataset(n_samples=2000)
    
    print(f"Dataset criado: {X.shape[0]} amostras, {X.shape[1]} features")
    print(f"Normal: {np.sum(y==0)}, Apneia: {np.sum(y==1)}")
    
    # Divide dataset
    from sklearn.model_selection import train_test_split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Treino: {len(X_train)}, Validacao: {len(X_val)}, Teste: {len(X_test)}")
    
    # Treina modelo
    print("Treinando modelo...")
    classifier = ApneaClassifier(input_shape=(X.shape[1],), learning_rate=0.001)
    model = classifier.compile_model()
    
    history = classifier.train(
        X_train, y_train, X_val, y_val,
        epochs=30, batch_size=32,
        model_save_path='models/realistic_model.h5'
    )
    
    # Testa modelo
    print("Testando modelo...")
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nRESULTADOS:")
    print(f"Acuracia: {accuracy:.1%}")
    print(f"Precisao: {precision:.1%}")
    print(f"Recall: {recall:.1%}")
    print(f"F1-Score: {f1:.1%}")
    print(f"AUC-ROC: {auc:.3f}")
    
    print("\nModelo realista salvo em: models/realistic_model.h5")
    print("Agora teste com: python test_realistic.py")

if __name__ == "__main__":
    main()