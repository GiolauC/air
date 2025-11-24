import os
import numpy as np
import pandas as pd
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
import pickle

class DatasetLoader:
    def __init__(self, data_dir: str, preprocessor: AudioPreprocessor, feature_extractor: FeatureExtractor):
        self.data_dir = data_dir
        self.preprocessor = preprocessor
        self.feature_extractor = feature_extractor
    
    def load_dataset_from_csv(self, csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Carrega dataset a partir de arquivo CSV com caminhos e labels"""
        df = pd.read_csv(csv_path)
        
        all_features = []
        all_labels = []
        
        for _, row in df.iterrows():
            file_path = os.path.join(self.data_dir, row['filename'])
            label = row['label']  # 0 = normal, 1 = apneia
            
            if os.path.exists(file_path):
                # Pré-processamento
                segments = self.preprocessor.preprocess_file(file_path, augment=True)
                
                # Extração de features
                features = self.feature_extractor.extract_features(segments)
                
                # Adiciona features e labels
                all_features.extend(features)
                all_labels.extend([label] * len(features))
        
        return np.array(all_features), np.array(all_labels)
    
    def create_synthetic_dataset(self, n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Cria dataset sintético para demonstração"""
        np.random.seed(42)
        
        # Simula features extraídas (13 MFCCs + 128 Mel + 4 outras = 145 features)
        n_features = 145
        
        # Gera dados sintéticos
        normal_samples = np.random.normal(0, 1, (n_samples//2, n_features))
        apneia_samples = np.random.normal(0.5, 1.2, (n_samples//2, n_features))
        
        # Adiciona padrões específicos para simular diferenças reais
        # Apneia: maior energia em baixas frequências, menor ZCR
        apneia_samples[:, -4] *= 0.7  # ZCR menor
        apneia_samples[:, -3] *= 1.3  # Energia maior
        
        X = np.vstack([normal_samples, apneia_samples])
        y = np.hstack([np.zeros(n_samples//2), np.ones(n_samples//2)])
        
        # Embaralha dados
        indices = np.random.permutation(len(X))
        X, y = X[indices], y[indices]
        
        return X, y
    
    def split_dataset(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2, val_size: float = 0.1) -> Tuple:
        """Divide dataset em treino, validação e teste"""
        # Primeiro split: treino+val vs teste
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Segundo split: treino vs validação
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_processed_data(self, data: Tuple, save_path: str):
        """Salva dados processados"""
        with open(save_path, 'wb') as f:
            pickle.dump(data, f)
    
    def load_processed_data(self, load_path: str) -> Tuple:
        """Carrega dados processados"""
        with open(load_path, 'rb') as f:
            return pickle.load(f)
    
    def get_dataset_info(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Retorna informações sobre o dataset"""
        return {
            'n_samples': len(X),
            'n_features': X.shape[1],
            'n_normal': np.sum(y == 0),
            'n_apneia': np.sum(y == 1),
            'class_balance': np.sum(y == 1) / len(y)
        }