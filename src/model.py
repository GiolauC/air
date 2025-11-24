import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Conv1D, MaxPooling1D, Dropout, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np

class ApneaClassifier:
    def __init__(self, input_shape: tuple, learning_rate: float = 0.001):
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
    
    def build_cnn_lstm_model(self) -> tf.keras.Model:
        """Constrói modelo CNN + LSTM para classificação de apneia"""
        model = Sequential([
            # Reshape para CNN 1D
            tf.keras.layers.Reshape((self.input_shape[0], 1), input_shape=self.input_shape),
            
            # Camadas CNN
            Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            
            Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(0.3),
            
            Conv1D(filters=256, kernel_size=3, activation='relu', padding='same'),
            BatchNormalization(),
            Dropout(0.3),
            
            # Camadas LSTM
            LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3),
            LSTM(64, dropout=0.3, recurrent_dropout=0.3),
            
            # Camadas densas
            Dense(128, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            
            Dense(64, activation='relu'),
            Dropout(0.3),
            
            # Camada de saída
            Dense(1, activation='sigmoid')
        ])
        
        return model
    
    def compile_model(self):
        """Compila o modelo"""
        self.model = self.build_cnn_lstm_model()
        
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def get_callbacks(self, model_save_path: str):
        """Define callbacks para treinamento"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray,
              epochs: int = 100, batch_size: int = 32,
              model_save_path: str = 'models/best_model.h5') -> dict:
        """Treina o modelo"""
        
        if self.model is None:
            self.compile_model()
        
        callbacks = self.get_callbacks(model_save_path)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Faz predições"""
        if self.model is None:
            raise ValueError("Modelo não foi treinado ainda")
        
        predictions = self.model.predict(X)
        return (predictions > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna probabilidades das predições"""
        if self.model is None:
            raise ValueError("Modelo não foi treinado ainda")
        
        return self.model.predict(X).flatten()
    
    def save_model(self, filepath: str):
        """Salva o modelo"""
        if self.model is not None:
            self.model.save(filepath)
    
    def load_model(self, filepath: str):
        """Carrega modelo salvo"""
        self.model = tf.keras.models.load_model(filepath)
    
    def get_model_summary(self) -> str:
        """Retorna resumo do modelo"""
        if self.model is not None:
            return self.model.summary()
        return "Modelo não foi construído ainda"