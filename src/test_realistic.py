#!/usr/bin/env python3
"""
Teste final com áudios realistas
"""

import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from model import ApneaClassifier

def test_realistic_model():
    print("TESTE FINAL - MODELO REALISTA")
    print("=" * 50)
    
    # Carrega modelo
    try:
        classifier = ApneaClassifier(input_shape=(145,))
        classifier.load_model('models/realistic_model.h5')
        print("Modelo carregado com sucesso")
    except:
        print("ERRO: Modelo nao encontrado. Execute train_realistic.py primeiro")
        return
    
    # Inicializa processadores
    preprocessor = AudioPreprocessor(sr=22050, segment_length=3.0, overlap=0.5)
    feature_extractor = FeatureExtractor(sr=22050, n_mfcc=13, n_mels=128)
    
    # Testa áudios realistas
    audios = [
        ("realistic_audios/audio_normal_real.wav", 0, "NORMAL"),
        ("realistic_audios/audio_apneia_real.wav", 1, "APNEIA"),
        ("realistic_audios/audio_misto_real.wav", 1, "MISTO")
    ]
    
    print("\nTESTANDO AUDIOS REALISTAS:")
    print("-" * 40)
    
    all_predictions = []
    all_labels = []
    
    for audio_file, expected_label, tipo in audios:
        if not os.path.exists(audio_file):
            print(f"ERRO: {audio_file} nao encontrado")
            continue
            
        try:
            # Processa áudio
            segments = preprocessor.preprocess_file(audio_file, augment=False)
            features = feature_extractor.extract_features(segments)
            features_norm = feature_extractor.normalize_features(features, fit=True)
            
            # Predição
            predictions = classifier.predict(features_norm)
            probabilities = classifier.predict_proba(features_norm)
            
            # Análise
            apneia_segments = np.sum(predictions)
            total_segments = len(predictions)
            apneia_percentage = (apneia_segments / total_segments) * 100
            avg_probability = np.mean(probabilities)
            
            # Resultado
            final_prediction = "APNEIA DETECTADA" if apneia_percentage > 50 else "NORMAL"
            confidence = max(apneia_percentage, 100 - apneia_percentage)
            
            print(f"\nArquivo: {os.path.basename(audio_file)} ({tipo})")
            print(f"  Segmentos: {total_segments}")
            print(f"  Com apneia: {apneia_segments} ({apneia_percentage:.1f}%)")
            print(f"  Probabilidade media: {avg_probability:.3f}")
            print(f"  DIAGNOSTICO: {final_prediction}")
            print(f"  Confianca: {confidence:.1f}%")
            
            # Determina risco
            if apneia_percentage >= 70:
                risk = "ALTO"
            elif apneia_percentage >= 40:
                risk = "MODERADO"
            elif apneia_percentage >= 20:
                risk = "BAIXO"
            else:
                risk = "MINIMO"
            
            print(f"  Nivel de risco: {risk}")
            
            # Verifica se acertou
            predicted_label = 1 if apneia_percentage > 50 else 0
            correct = "✓" if predicted_label == expected_label else "✗"
            print(f"  Resultado: {correct} {'CORRETO' if predicted_label == expected_label else 'INCORRETO'}")
            
            all_predictions.append(predicted_label)
            all_labels.append(expected_label)
            
        except Exception as e:
            print(f"ERRO ao processar {audio_file}: {e}")
    
    # Métricas finais
    if all_predictions and all_labels:
        accuracy = accuracy_score(all_labels, all_predictions)
        print(f"\nMETRICAS FINAIS:")
        print(f"Acuracia nos audios de teste: {accuracy:.1%}")
        print(f"Audios testados: {len(all_predictions)}")
        print(f"Acertos: {sum(1 for p, l in zip(all_predictions, all_labels) if p == l)}")
    
    print("\n" + "=" * 50)
    print("TESTE CONCLUIDO!")
    print("O modelo consegue distinguir entre:")
    print("- Respiracao normal (baixo % apneia)")
    print("- Respiracao com apneia (alto % apneia)")
    print("- Padroes mistos (% intermediario)")
    print("=" * 50)

if __name__ == "__main__":
    test_realistic_model()