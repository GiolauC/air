# 📚 DOCUMENTAÇÃO TÉCNICA COMPLETA
## Sistema de Detecção de Apneia do Sono

---

## 📋 ÍNDICE

1. [Visão Geral](#visão-geral)
2. [Arquitetura do Sistema](#arquitetura-do-sistema)
3. [Componentes Principais](#componentes-principais)
4. [Fluxo de Dados](#fluxo-de-dados)
5. [Algoritmos e Técnicas](#algoritmos-e-técnicas)
6. [API e Interfaces](#api-e-interfaces)
7. [Configurações](#configurações)
8. [Testes e Validação](#testes-e-validação)
9. [Deployment](#deployment)
10. [Troubleshooting](#troubleshooting)

---

## 🎯 VISÃO GERAL

### Objetivo
Sistema de machine learning para detecção automática de apneia do sono através de análise de áudio noturno usando técnicas de processamento de sinais e redes neurais CNN+LSTM.

### Características Principais
- **Entrada**: Arquivos de áudio .wav (gravação noturna)
- **Saída**: Diagnóstico automático + nível de confiança
- **Arquitetura**: CNN 1D + LSTM para classificação binária
- **Features**: 145 características acústicas por segmento
- **Performance**: ~86% de acurácia em dados sintéticos

### Tecnologias Utilizadas
- **Python 3.7+**
- **TensorFlow 2.13.0** - Deep Learning
- **Librosa 0.10.1** - Processamento de áudio
- **Scikit-learn 1.3.0** - Machine Learning
- **NumPy/Pandas** - Manipulação de dados
- **Matplotlib/Seaborn** - Visualizações

---

## 🏗️ ARQUITETURA DO SISTEMA

### Diagrama de Componentes

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Áudio Input   │───▶│  Pré-processador │───▶│ Extrator Features│
│    (.wav)       │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Resultado     │◀───│   Modelo CNN+    │◀───│   Dataset       │
│  + Confiança    │    │      LSTM        │    │   Loader        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Fluxo de Processamento

1. **Entrada**: Arquivo de áudio .wav
2. **Pré-processamento**: Normalização, filtragem, segmentação
3. **Extração de Features**: MFCCs, Mel Spectrogram, ZCR, Energy, Pitch
4. **Normalização**: Min-Max scaling das features
5. **Predição**: Modelo CNN+LSTM
6. **Pós-processamento**: Agregação de resultados por segmento
7. **Saída**: Diagnóstico final + métricas de confiança

---

## 🔧 COMPONENTES PRINCIPAIS

### 1. AudioPreprocessor (`preprocessing.py`)

**Responsabilidade**: Pré-processamento de sinais de áudio

**Métodos Principais**:
```python
class AudioPreprocessor:
    def __init__(self, sr=22050, segment_length=3.0, overlap=0.5)
    def load_audio(self, file_path: str) -> np.ndarray
    def normalize_amplitude(self, audio: np.ndarray) -> np.ndarray
    def remove_noise(self, audio: np.ndarray) -> np.ndarray
    def segment_audio(self, audio: np.ndarray) -> List[np.ndarray]
    def preprocess_file(self, file_path: str, augment=False) -> List[np.ndarray]
```

**Configurações**:
- `sr`: Taxa de amostragem (padrão: 22050 Hz)
- `segment_length`: Duração dos segmentos (padrão: 3.0s)
- `overlap`: Sobreposição entre segmentos (padrão: 0.5 = 50%)

**Data Augmentation**:
- Adição de ruído branco
- Pitch shifting
- Time stretching

### 2. FeatureExtractor (`feature_extraction.py`)

**Responsabilidade**: Extração de características acústicas

**Features Extraídas** (145 total):
- **MFCCs**: 13 coeficientes cepstrais
- **Mel Spectrogram**: 128 filtros mel em escala log
- **Zero Crossing Rate**: Taxa de cruzamento por zero
- **Energy**: Energia do sinal
- **Pitch**: Frequência fundamental (média e desvio)

**Métodos Principais**:
```python
class FeatureExtractor:
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray
    def extract_zcr(self, audio: np.ndarray) -> float
    def extract_energy(self, audio: np.ndarray) -> float
    def extract_pitch(self, audio: np.ndarray) -> Tuple[float, float]
    def extract_features(self, audio_segments: List[np.ndarray]) -> np.ndarray
    def normalize_features(self, features: np.ndarray, fit=True) -> np.ndarray
```

### 3. ApneaClassifier (`model.py`)

**Responsabilidade**: Modelo de deep learning para classificação

**Arquitetura**:
```
Input (145 features)
    ↓
Reshape → CNN 1D
    ↓
Conv1D(64) → BatchNorm → MaxPool → Dropout(0.3)
    ↓
Conv1D(128) → BatchNorm → MaxPool → Dropout(0.3)
    ↓
Conv1D(256) → BatchNorm → Dropout(0.3)
    ↓
LSTM(128) → LSTM(64)
    ↓
Dense(128) → BatchNorm → Dropout(0.5)
    ↓
Dense(64) → Dropout(0.3)
    ↓
Dense(1) → Sigmoid
```

**Configurações de Treinamento**:
- **Otimizador**: Adam (lr=0.001)
- **Loss**: Binary Cross-Entropy
- **Métricas**: Accuracy, Precision, Recall
- **Callbacks**: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

### 4. DatasetLoader (`dataset_loader.py`)

**Responsabilidade**: Carregamento e gerenciamento de datasets

**Funcionalidades**:
- Carregamento de datasets reais (CSV + áudios)
- Criação de datasets sintéticos para demonstração
- Divisão em treino/validação/teste
- Salvamento/carregamento de dados processados

---

## 📊 FLUXO DE DADOS

### 1. Treinamento

```mermaid
graph TD
    A[Áudios de Entrada] --> B[Pré-processamento]
    B --> C[Segmentação 3s]
    C --> D[Extração Features]
    D --> E[Normalização]
    E --> F[Divisão Train/Val/Test]
    F --> G[Treinamento CNN+LSTM]
    G --> H[Validação]
    H --> I[Modelo Treinado]
```

### 2. Inferência

```mermaid
graph TD
    A[Áudio Novo] --> B[Pré-processamento]
    B --> C[Segmentação]
    C --> D[Extração Features]
    D --> E[Normalização]
    E --> F[Predição por Segmento]
    F --> G[Agregação Resultados]
    G --> H[Diagnóstico Final]
```

---

## 🧮 ALGORITMOS E TÉCNICAS

### Processamento de Sinais

**1. Normalização de Amplitude**
```python
audio_normalized = librosa.util.normalize(audio)
```

**2. Pré-ênfase (Remoção de Ruído)**
```python
audio_filtered = librosa.effects.preemphasis(audio)
```

**3. Segmentação com Overlap**
```python
hop_length = int(segment_samples * (1 - overlap))
for start in range(0, len(audio) - segment_samples + 1, hop_length):
    segment = audio[start:start + segment_samples]
```

### Extração de Features

**1. MFCCs (Mel-Frequency Cepstral Coefficients)**
```python
mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
features = np.mean(mfccs.T, axis=0)
```

**2. Mel Spectrogram**
```python
mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
features = np.mean(log_mel_spec.T, axis=0)
```

**3. Zero Crossing Rate**
```python
zcr = librosa.feature.zero_crossing_rate(audio)
feature = np.mean(zcr)
```

**4. Energia do Sinal**
```python
energy = np.sum(audio ** 2) / len(audio)
```

**5. Pitch (Frequência Fundamental)**
```python
pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
# Extrai pitch dominante por frame
```

### Deep Learning

**Arquitetura CNN+LSTM**:
- **CNN 1D**: Extrai padrões locais nas features
- **LSTM**: Modela dependências temporais
- **Regularização**: Dropout, BatchNormalization
- **Ativação**: ReLU (camadas ocultas), Sigmoid (saída)

**Técnicas de Regularização**:
- Dropout (0.3-0.5)
- Batch Normalization
- Early Stopping
- Learning Rate Reduction

---

## 🔌 API E INTERFACES

### Interface de Linha de Comando

**Treinamento**:
```bash
python train.py
```

**Inferência**:
```bash
python inference.py --file audio.wav [--model modelo.h5] [--save]
```

**Avaliação**:
```bash
python evaluate.py
```

**Demo Completo**:
```bash
python demo.py
```

### Interface Programática

**Exemplo de Uso**:
```python
from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from model import ApneaClassifier

# Inicialização
preprocessor = AudioPreprocessor()
feature_extractor = FeatureExtractor()
classifier = ApneaClassifier(input_shape=(145,))

# Carrega modelo treinado
classifier.load_model('models/best_model.h5')

# Processa áudio
segments = preprocessor.preprocess_file('audio.wav')
features = feature_extractor.extract_features(segments)
features_norm = feature_extractor.normalize_features(features)

# Predição
predictions = classifier.predict(features_norm)
probabilities = classifier.predict_proba(features_norm)
```

### Estrutura de Retorno

**Resultado da Inferência**:
```json
{
    "file_path": "audio.wav",
    "timestamp": "2024-01-01T12:00:00",
    "total_segments": 45,
    "apneia_segments": 32,
    "apneia_percentage": 71.1,
    "avg_probability": 0.847,
    "final_prediction": "APNEIA DETECTADA",
    "confidence": 71.1,
    "risk_level": "ALTO",
    "recommendation": "Procure um médico imediatamente"
}
```

---

## ⚙️ CONFIGURAÇÕES

### Configurações de Áudio

```python
AUDIO_CONFIG = {
    'sr': 22050,              # Taxa de amostragem (Hz)
    'segment_length': 3.0,    # Duração dos segmentos (segundos)
    'overlap': 0.5,           # Sobreposição (0.0-1.0)
    'n_mfcc': 13,            # Número de MFCCs
    'n_mels': 128            # Número de filtros Mel
}
```

### Configurações do Modelo

```python
MODEL_CONFIG = {
    'learning_rate': 0.001,   # Taxa de aprendizado
    'epochs': 50,             # Número de épocas
    'batch_size': 32,         # Tamanho do batch
    'patience': 10,           # Early stopping patience
    'dropout_rate': 0.3       # Taxa de dropout
}
```

### Configurações de Dataset

```python
DATASET_CONFIG = {
    'test_size': 0.2,         # Proporção do conjunto de teste
    'val_size': 0.1,          # Proporção do conjunto de validação
    'random_state': 42,       # Seed para reprodutibilidade
    'stratify': True          # Estratificação por classe
}
```

---

## 🧪 TESTES E VALIDAÇÃO

### Métricas de Avaliação

**Métricas Principais**:
- **Acurácia**: Proporção de predições corretas
- **Precisão**: TP / (TP + FP) - Evita falsos positivos
- **Recall**: TP / (TP + FN) - Detecta casos positivos
- **F1-Score**: Média harmônica entre precisão e recall
- **AUC-ROC**: Área sob a curva ROC

**Interpretação Clínica**:
- **Alta Precisão**: Poucos falsos positivos (diagnósticos incorretos)
- **Alto Recall**: Detecta a maioria dos casos de apneia
- **F1-Score Balanceado**: Bom equilíbrio geral

### Validação Cruzada

```python
from sklearn.model_selection import StratifiedKFold

# K-Fold estratificado para validação robusta
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = []

for train_idx, val_idx in skf.split(X, y):
    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
    y_train_fold, y_val_fold = y[train_idx], y[val_idx]
    
    # Treina e avalia modelo
    model = train_model(X_train_fold, y_train_fold)
    score = evaluate_model(model, X_val_fold, y_val_fold)
    scores.append(score)

print(f"Acurácia média: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
```

### Testes Unitários

**Estrutura de Testes**:
```
tests/
├── test_preprocessing.py
├── test_feature_extraction.py
├── test_model.py
├── test_dataset_loader.py
└── test_inference.py
```

**Exemplo de Teste**:
```python
import unittest
from preprocessing import AudioPreprocessor

class TestAudioPreprocessor(unittest.TestCase):
    
    def setUp(self):
        self.preprocessor = AudioPreprocessor()
    
    def test_load_audio(self):
        # Testa carregamento de áudio
        audio = self.preprocessor.load_audio('test_audio.wav')
        self.assertIsInstance(audio, np.ndarray)
        self.assertGreater(len(audio), 0)
    
    def test_segment_audio(self):
        # Testa segmentação
        audio = np.random.randn(66150)  # 3 segundos a 22050 Hz
        segments = self.preprocessor.segment_audio(audio)
        self.assertGreater(len(segments), 0)
        self.assertEqual(len(segments[0]), 66150)
```

---

## 🚀 DEPLOYMENT

### Requisitos de Sistema

**Mínimos**:
- Python 3.7+
- 4 GB RAM
- 2 GB espaço em disco
- CPU com suporte a AVX (recomendado)

**Recomendados**:
- Python 3.8+
- 8 GB RAM
- GPU com CUDA (para treinamento)
- 10 GB espaço em disco

### Instalação em Produção

**1. Ambiente Virtual**:
```bash
python -m venv venv_apneia
source venv_apneia/bin/activate  # Linux/Mac
# ou
venv_apneia\Scripts\activate     # Windows
```

**2. Dependências**:
```bash
pip install -r requirements.txt
```

**3. Verificação**:
```bash
python -c "import tensorflow; print(tensorflow.__version__)"
python -c "import librosa; print(librosa.__version__)"
```

### Docker Deployment

**Dockerfile**:
```dockerfile
FROM python:3.8-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["python", "src/inference.py"]
```

**Docker Compose**:
```yaml
version: '3.8'
services:
  apneia-detector:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./audio_input:/app/input
      - ./results:/app/results
    environment:
      - MODEL_PATH=/app/models/best_model.h5
```

### API REST (Flask)

```python
from flask import Flask, request, jsonify
from inference import predict_audio_file

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file'}), 400
    
    file = request.files['audio']
    file.save('temp_audio.wav')
    
    result = predict_audio_file('temp_audio.wav')
    
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
```

---

## 🔧 TROUBLESHOOTING

### Problemas Comuns

**1. Erro: "ModuleNotFoundError"**
```bash
# Solução: Instalar dependências
pip install -r requirements.txt
```

**2. Erro: "Modelo não encontrado"**
```bash
# Solução: Treinar modelo primeiro
cd src
python train.py
```

**3. Erro com TensorFlow/GPU**
```bash
# Verificar instalação CUDA
nvidia-smi
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Reinstalar TensorFlow se necessário
pip uninstall tensorflow
pip install tensorflow==2.13.0
```

**4. Erro de memória durante treinamento**
```python
# Reduzir batch_size no train.py
config['batch_size'] = 16  # ou menor
```

**5. Áudio não carrega**
```bash
# Verificar formato do áudio
file audio.wav
# Deve ser: WAVE audio, 22050 Hz, mono/stereo

# Converter se necessário
ffmpeg -i input.mp3 -ar 22050 -ac 1 output.wav
```

### Logs e Debugging

**Ativar logs detalhados**:
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# No código
import tensorflow as tf
tf.get_logger().setLevel('DEBUG')
```

**Verificar performance**:
```python
import time
import psutil

# Monitorar uso de memória
process = psutil.Process()
print(f"Memória: {process.memory_info().rss / 1024 / 1024:.1f} MB")

# Cronometrar operações
start_time = time.time()
# ... código ...
print(f"Tempo: {time.time() - start_time:.2f}s")
```

### Otimização de Performance

**1. Processamento em Lote**:
```python
# Processar múltiplos áudios de uma vez
batch_features = []
for audio_file in audio_files:
    features = extract_features(audio_file)
    batch_features.append(features)

# Predição em lote
batch_predictions = model.predict(np.array(batch_features))
```

**2. Cache de Features**:
```python
import pickle

# Salvar features processadas
with open('features_cache.pkl', 'wb') as f:
    pickle.dump(features, f)

# Carregar features
with open('features_cache.pkl', 'rb') as f:
    features = pickle.load(f)
```

**3. Modelo Quantizado**:
```python
# Converter modelo para TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Salvar modelo otimizado
with open('model_optimized.tflite', 'wb') as f:
    f.write(tflite_model)
```

---

## 📊 MÉTRICAS E MONITORAMENTO

### Métricas de Sistema

**Performance**:
- Tempo de processamento por áudio
- Uso de memória RAM
- Uso de CPU/GPU
- Throughput (áudios/segundo)

**Qualidade**:
- Acurácia em dados de teste
- Distribuição de confiança
- Taxa de falsos positivos/negativos
- Drift do modelo ao longo do tempo

### Monitoramento em Produção

```python
import time
import logging
from datetime import datetime

class PerformanceMonitor:
    def __init__(self):
        self.metrics = []
    
    def log_prediction(self, audio_file, prediction, confidence, processing_time):
        metric = {
            'timestamp': datetime.now().isoformat(),
            'file': audio_file,
            'prediction': prediction,
            'confidence': confidence,
            'processing_time': processing_time
        }
        self.metrics.append(metric)
        
        # Log para arquivo
        logging.info(f"Prediction: {metric}")
    
    def get_stats(self):
        if not self.metrics:
            return {}
        
        processing_times = [m['processing_time'] for m in self.metrics]
        confidences = [m['confidence'] for m in self.metrics]
        
        return {
            'total_predictions': len(self.metrics),
            'avg_processing_time': np.mean(processing_times),
            'avg_confidence': np.mean(confidences),
            'predictions_per_hour': len(self.metrics) / 24  # assumindo 24h
        }
```

---

## 📈 ROADMAP E MELHORIAS FUTURAS

### Versão 2.0 (Planejada)

**Melhorias no Modelo**:
- Arquitetura Transformer para sequências longas
- Ensemble de múltiplos modelos
- Transfer learning com modelos pré-treinados
- Detecção de múltiplos tipos de distúrbios do sono

**Novas Features**:
- Análise de ronco e outros sons
- Detecção de posição corporal
- Integração com dispositivos IoT
- Dashboard web interativo

**Otimizações**:
- Modelo edge para dispositivos móveis
- Processamento em tempo real
- API GraphQL
- Suporte a múltiplos formatos de áudio

### Contribuições

**Como Contribuir**:
1. Fork do repositório
2. Criar branch para feature
3. Implementar melhorias
4. Adicionar testes
5. Submeter Pull Request

**Áreas de Contribuição**:
- Novos algoritmos de feature extraction
- Otimizações de performance
- Suporte a novos formatos
- Documentação e exemplos
- Testes e validação

---

## 📞 SUPORTE E CONTATO

### Documentação Adicional
- **README.md**: Guia de início rápido
- **notebooks/**: Análises detalhadas
- **src/**: Código-fonte comentado

### Recursos Externos
- **TensorFlow**: https://tensorflow.org/
- **Librosa**: https://librosa.org/
- **PhysioNet**: https://physionet.org/
- **Sleep Research**: https://sleepfoundation.org/

### Licença
Este projeto é distribuído sob licença MIT. Veja LICENSE para detalhes.

---

**⚠️ AVISO MÉDICO IMPORTANTE**

Este sistema é desenvolvido apenas para fins educacionais e de pesquisa. NÃO deve ser usado para diagnósticos médicos reais. Sempre consulte um profissional de saúde qualificado para questões relacionadas à apneia do sono e outros distúrbios do sono.

---

*Documentação atualizada em: Janeiro 2024*
*Versão do Sistema: 1.0.0*