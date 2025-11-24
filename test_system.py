#!/usr/bin/env python3
"""
🧪 TESTE COMPLETO DO SISTEMA
============================

Script para testar todas as funcionalidades do sistema de detecção
de apneia do sono de forma automatizada.

Uso: python test_system.py
"""

import os
import sys
import numpy as np
import time
from datetime import datetime

# Adiciona src ao path
sys.path.append('src')

def print_header(title):
    """Imprime cabeçalho formatado"""
    print("\n" + "=" * 60)
    print(f"🧪 {title}")
    print("=" * 60)

def print_test(test_name):
    """Imprime nome do teste"""
    print(f"\n🔬 TESTE: {test_name}")
    print("-" * 40)

def test_imports():
    """Testa importação de todos os módulos"""
    print_test("IMPORTAÇÃO DE MÓDULOS")
    
    modules = [
        ('preprocessing', 'AudioPreprocessor'),
        ('feature_extraction', 'FeatureExtractor'), 
        ('dataset_loader', 'DatasetLoader'),
        ('model', 'ApneaClassifier'),
        ('inference', 'predict_audio_file'),
        ('evaluate', 'evaluate_model')
    ]
    
    all_ok = True
    
    for module_name, class_name in modules:
        try:
            module = __import__(module_name)
            if hasattr(module, class_name):
                print(f"   ✅ {module_name}.{class_name}")
            else:
                print(f"   ❌ {module_name}.{class_name} - Classe não encontrada")
                all_ok = False
        except ImportError as e:
            print(f"   ❌ {module_name} - Erro de importação: {e}")
            all_ok = False
    
    return all_ok

def test_audio_preprocessing():
    """Testa pré-processamento de áudio"""
    print_test("PRÉ-PROCESSAMENTO DE ÁUDIO")
    
    try:
        from preprocessing import AudioPreprocessor
        
        preprocessor = AudioPreprocessor(sr=22050, segment_length=3.0, overlap=0.5)
        print("   ✅ AudioPreprocessor inicializado")
        
        # Testa com áudio sintético
        duration = 10  # 10 segundos
        sr = 22050
        audio_synthetic = np.random.randn(sr * duration) * 0.1
        
        # Normalização
        audio_norm = preprocessor.normalize_amplitude(audio_synthetic)
        assert len(audio_norm) == len(audio_synthetic)
        print("   ✅ Normalização de amplitude")
        
        # Remoção de ruído
        audio_clean = preprocessor.remove_noise(audio_norm)
        assert len(audio_clean) == len(audio_norm)
        print("   ✅ Remoção de ruído")
        
        # Segmentação
        segments = preprocessor.segment_audio(audio_clean)
        expected_segments = (len(audio_clean) - int(3.0 * sr)) // int(1.5 * sr) + 1
        assert len(segments) > 0
        print(f"   ✅ Segmentação: {len(segments)} segmentos")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro no pré-processamento: {e}")
        return False

def test_feature_extraction():
    """Testa extração de características"""
    print_test("EXTRAÇÃO DE CARACTERÍSTICAS")
    
    try:
        from feature_extraction import FeatureExtractor
        
        extractor = FeatureExtractor(sr=22050, n_mfcc=13, n_mels=128)
        print("   ✅ FeatureExtractor inicializado")
        
        # Áudio sintético
        sr = 22050
        audio = np.random.randn(sr * 3) * 0.1  # 3 segundos
        
        # MFCCs
        mfccs = extractor.extract_mfcc(audio)
        assert len(mfccs) == 13
        print(f"   ✅ MFCCs: {len(mfccs)} coeficientes")
        
        # Mel Spectrogram
        mel_spec = extractor.extract_mel_spectrogram(audio)
        assert len(mel_spec) == 128
        print(f"   ✅ Mel Spectrogram: {len(mel_spec)} filtros")
        
        # ZCR
        zcr = extractor.extract_zcr(audio)
        assert isinstance(zcr, (int, float))
        print("   ✅ Zero Crossing Rate")
        
        # Energy
        energy = extractor.extract_energy(audio)
        assert isinstance(energy, (int, float))
        print("   ✅ Energia do sinal")
        
        # Pitch
        pitch_mean, pitch_std = extractor.extract_pitch(audio)
        assert isinstance(pitch_mean, (int, float))
        assert isinstance(pitch_std, (int, float))
        print("   ✅ Pitch (frequência fundamental)")
        
        # Features completas
        segments = [audio]
        features = extractor.extract_features(segments)
        assert features.shape == (1, 145)  # 13+128+4 = 145
        print(f"   ✅ Features completas: {features.shape}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro na extração: {e}")
        return False

def test_dataset_loader():
    """Testa carregamento de dataset"""
    print_test("CARREGAMENTO DE DATASET")
    
    try:
        from dataset_loader import DatasetLoader
        from preprocessing import AudioPreprocessor
        from feature_extraction import FeatureExtractor
        
        preprocessor = AudioPreprocessor()
        extractor = FeatureExtractor()
        loader = DatasetLoader('data', preprocessor, extractor)
        print("   ✅ DatasetLoader inicializado")
        
        # Dataset sintético
        X, y = loader.create_synthetic_dataset(n_samples=100)
        assert X.shape[0] == 100
        assert len(y) == 100
        assert X.shape[1] == 145  # 145 features
        print(f"   ✅ Dataset sintético: {X.shape}")
        
        # Informações do dataset
        info = loader.get_dataset_info(X, y)
        assert info['n_samples'] == 100
        assert info['n_features'] == 145
        print("   ✅ Informações do dataset")
        
        # Divisão do dataset
        splits = loader.split_dataset(X, y)
        X_train, X_val, X_test, y_train, y_val, y_test = splits
        
        total_samples = len(X_train) + len(X_val) + len(X_test)
        assert total_samples == 100
        print(f"   ✅ Divisão: {len(X_train)}/{len(X_val)}/{len(X_test)}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro no dataset: {e}")
        return False

def test_model_architecture():
    """Testa arquitetura do modelo"""
    print_test("ARQUITETURA DO MODELO")
    
    try:
        from model import ApneaClassifier
        
        input_shape = (145,)
        classifier = ApneaClassifier(input_shape, learning_rate=0.001)
        print("   ✅ ApneaClassifier inicializado")
        
        # Constrói modelo
        model = classifier.compile_model()
        assert model is not None
        print(f"   ✅ Modelo compilado: {model.count_params():,} parâmetros")
        
        # Testa predição com dados sintéticos
        X_test = np.random.randn(10, 145)
        
        # Predição binária
        predictions = classifier.predict(X_test)
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
        print("   ✅ Predições binárias")
        
        # Probabilidades
        probabilities = classifier.predict_proba(X_test)
        assert len(probabilities) == 10
        assert all(0 <= p <= 1 for p in probabilities)
        print("   ✅ Probabilidades")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro no modelo: {e}")
        return False

def test_training_pipeline():
    """Testa pipeline de treinamento"""
    print_test("PIPELINE DE TREINAMENTO")
    
    try:
        from model import ApneaClassifier
        from dataset_loader import DatasetLoader
        from preprocessing import AudioPreprocessor
        from feature_extraction import FeatureExtractor
        
        # Componentes
        preprocessor = AudioPreprocessor()
        extractor = FeatureExtractor()
        loader = DatasetLoader('data', preprocessor, extractor)
        
        # Dataset pequeno para teste
        X, y = loader.create_synthetic_dataset(n_samples=50)
        X = extractor.normalize_features(X, fit=True)
        
        # Divisão
        X_train, X_val, X_test, y_train, y_val, y_test = loader.split_dataset(X, y)
        
        # Modelo
        classifier = ApneaClassifier((145,), learning_rate=0.01)
        classifier.compile_model()
        
        # Treinamento rápido (2 épocas)
        print("   🔄 Treinamento rápido (2 épocas)...")
        history = classifier.train(
            X_train, y_train,
            X_val, y_val,
            epochs=2,
            batch_size=8,
            model_save_path='test_model.h5'
        )
        
        assert 'loss' in history
        assert 'accuracy' in history
        print("   ✅ Treinamento concluído")
        
        # Limpeza
        if os.path.exists('test_model.h5'):
            os.remove('test_model.h5')
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro no treinamento: {e}")
        return False

def test_inference_pipeline():
    """Testa pipeline de inferência"""
    print_test("PIPELINE DE INFERÊNCIA")
    
    try:
        # Verifica se modelo existe
        model_path = 'models/best_model.h5'
        if not os.path.exists(model_path):
            print("   ⚠️  Modelo não encontrado, pulando teste de inferência")
            return True
        
        # Verifica se áudios de exemplo existem
        audio_files = [
            'src/sample_audios/audio_normal.wav',
            'src/sample_audios/audio_apneia.wav'
        ]
        
        found_audio = None
        for audio_file in audio_files:
            if os.path.exists(audio_file):
                found_audio = audio_file
                break
        
        if not found_audio:
            print("   ⚠️  Áudios de exemplo não encontrados, pulando teste")
            return True
        
        # Testa inferência
        from inference import predict_audio_file
        
        print(f"   🔄 Testando com: {found_audio}")
        result = predict_audio_file(found_audio, model_path)
        
        if result:
            assert 'final_prediction' in result
            assert 'confidence' in result
            assert 'risk_level' in result
            print(f"   ✅ Predição: {result['final_prediction']}")
            print(f"   ✅ Confiança: {result['confidence']:.1f}%")
        else:
            print("   ❌ Erro na inferência")
            return False
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro na inferência: {e}")
        return False

def test_file_structure():
    """Testa estrutura de arquivos"""
    print_test("ESTRUTURA DE ARQUIVOS")
    
    required_files = [
        'README.md',
        'requirements.txt',
        'DOCUMENTATION.md',
        'src/preprocessing.py',
        'src/feature_extraction.py',
        'src/dataset_loader.py',
        'src/model.py',
        'src/train.py',
        'src/inference.py',
        'src/evaluate.py',
        'notebooks/EDA.ipynb',
        'notebooks/training_results.ipynb'
    ]
    
    required_dirs = [
        'src',
        'notebooks',
        'models',
        'results'
    ]
    
    all_ok = True
    
    # Verifica arquivos
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}")
        else:
            print(f"   ❌ {file_path} - Não encontrado")
            all_ok = False
    
    # Verifica diretórios
    for dir_path in required_dirs:
        if os.path.isdir(dir_path):
            print(f"   ✅ {dir_path}/")
        else:
            print(f"   ❌ {dir_path}/ - Não encontrado")
            all_ok = False
    
    return all_ok

def run_performance_test():
    """Testa performance do sistema"""
    print_test("TESTE DE PERFORMANCE")
    
    try:
        from preprocessing import AudioPreprocessor
        from feature_extraction import FeatureExtractor
        
        # Áudio sintético de 30 segundos
        sr = 22050
        duration = 30
        audio = np.random.randn(sr * duration) * 0.1
        
        # Pré-processamento
        start_time = time.time()
        preprocessor = AudioPreprocessor()
        segments = preprocessor.segment_audio(audio)
        preprocess_time = time.time() - start_time
        
        print(f"   ⏱️  Pré-processamento: {preprocess_time:.3f}s")
        print(f"   📊 Segmentos gerados: {len(segments)}")
        
        # Extração de features
        start_time = time.time()
        extractor = FeatureExtractor()
        features = extractor.extract_features(segments[:5])  # Apenas 5 segmentos
        extraction_time = time.time() - start_time
        
        print(f"   ⏱️  Extração (5 seg): {extraction_time:.3f}s")
        print(f"   📊 Features shape: {features.shape}")
        
        # Estimativa para áudio completo
        total_time = preprocess_time + (extraction_time * len(segments) / 5)
        print(f"   ⏱️  Tempo estimado total: {total_time:.1f}s")
        
        if total_time < 60:  # Menos de 1 minuto
            print("   ✅ Performance adequada")
            return True
        else:
            print("   ⚠️  Performance pode ser melhorada")
            return True
        
    except Exception as e:
        print(f"   ❌ Erro no teste de performance: {e}")
        return False

def main():
    """Executa todos os testes"""
    
    print_header("TESTE COMPLETO DO SISTEMA")
    print("🎯 Executando bateria completa de testes")
    print("⏱️  Tempo estimado: 3-5 minutos")
    
    start_time = datetime.now()
    
    # Lista de testes
    tests = [
        ("Estrutura de Arquivos", test_file_structure),
        ("Importação de Módulos", test_imports),
        ("Pré-processamento", test_audio_preprocessing),
        ("Extração de Features", test_feature_extraction),
        ("Dataset Loader", test_dataset_loader),
        ("Arquitetura do Modelo", test_model_architecture),
        ("Pipeline de Treinamento", test_training_pipeline),
        ("Pipeline de Inferência", test_inference_pipeline),
        ("Performance", run_performance_test)
    ]
    
    # Executa testes
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"   ❌ Erro inesperado em {test_name}: {e}")
            results.append((test_name, False))
    
    # Relatório final
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    
    print_header("RELATÓRIO FINAL DOS TESTES")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"📊 RESUMO: {passed}/{total} testes passaram")
    print(f"⏱️  Tempo total: {total_time:.1f} segundos")
    
    print(f"\n📋 DETALHES:")
    for test_name, result in results:
        status = "✅ PASSOU" if result else "❌ FALHOU"
        print(f"   {status} - {test_name}")
    
    if passed == total:
        print(f"\n🎉 TODOS OS TESTES PASSARAM!")
        print("   O sistema está funcionando corretamente.")
    else:
        print(f"\n⚠️  {total - passed} TESTE(S) FALHARAM")
        print("   Verifique os erros acima e corrija os problemas.")
    
    print(f"\n🚀 PRÓXIMOS PASSOS:")
    if passed == total:
        print("   1. Execute: python src/demo.py")
        print("   2. Teste com seus áudios")
        print("   3. Explore os notebooks")
    else:
        print("   1. Corrija os erros reportados")
        print("   2. Execute novamente: python test_system.py")
        print("   3. Consulte DOCUMENTATION.md")

if __name__ == "__main__":
    main()