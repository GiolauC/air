import os
import sys
import argparse
import numpy as np
from datetime import datetime

# Adiciona src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import AudioPreprocessor
from feature_extraction import FeatureExtractor
from model import ApneaClassifier

def predict_audio_file(file_path: str, model_path: str = 'models/best_model.h5'):
    """Faz predição em um arquivo de áudio"""
    
    print(f"Analisando arquivo: {file_path}")
    print("-" * 50)
    
    # Verifica se arquivo existe
    if not os.path.exists(file_path):
        print(f"❌ Arquivo não encontrado: {file_path}")
        return None
    
    # Verifica se modelo existe
    if not os.path.exists(model_path):
        print(f"❌ Modelo não encontrado: {model_path}")
        print("Execute o treinamento primeiro: python train.py")
        return None
    
    try:
        # Inicializa componentes
        print("Inicializando componentes...")
        preprocessor = AudioPreprocessor(sr=22050, segment_length=3.0, overlap=0.5)
        feature_extractor = FeatureExtractor(sr=22050, n_mfcc=13, n_mels=128)
        
        # Pre-processamento
        print("Pre-processando audio...")
        segments = preprocessor.preprocess_file(file_path, augment=False)
        print(f"   - {len(segments)} segmentos extraidos")
        
        if len(segments) == 0:
            print("Nenhum segmento valido encontrado no audio")
            return None
        
        # Extracao de features
        print("Extraindo caracteristicas...")
        features = feature_extractor.extract_features(segments)
        features_normalized = feature_extractor.normalize_features(features, fit=True)
        print(f"   - {features.shape[1]} caracteristicas por segmento")
        
        # Carrega modelo
        print("Carregando modelo...")
        input_shape = (features_normalized.shape[1],)
        classifier = ApneaClassifier(input_shape)
        classifier.load_model(model_path)
        
        # Faz predicoes
        print("Fazendo predicoes...")
        predictions = classifier.predict(features_normalized)
        probabilities = classifier.predict_proba(features_normalized)
        
        # Análise dos resultados
        apneia_segments = np.sum(predictions)
        total_segments = len(predictions)
        apneia_percentage = (apneia_segments / total_segments) * 100
        avg_probability = np.mean(probabilities)
        
        # Resultado final
        final_prediction = "APNEIA DETECTADA" if apneia_percentage > 50 else "NORMAL"
        confidence = max(apneia_percentage, 100 - apneia_percentage)
        
        # Exibe resultados
        print("\nRESULTADOS DA ANALISE:")
        print("=" * 40)
        print(f"Arquivo: {os.path.basename(file_path)}")
        print(f"Duracao analisada: ~{total_segments * 3:.1f} segundos")
        print(f"Segmentos totais: {total_segments}")
        print(f"Segmentos com apneia: {apneia_segments}")
        print(f"Percentual de apneia: {apneia_percentage:.1f}%")
        print(f"Probabilidade media: {avg_probability:.3f}")
        print(f"\nDIAGNOSTICO: {final_prediction}")
        print(f"Confianca: {confidence:.1f}%")
        
        # Classificação de risco
        if apneia_percentage >= 70:
            risk_level = "ALTO"
            recommendation = "Procure um médico imediatamente"
        elif apneia_percentage >= 40:
            risk_level = "MODERADO"
            recommendation = "Consulte um especialista em sono"
        elif apneia_percentage >= 20:
            risk_level = "BAIXO"
            recommendation = "Monitore os sintomas"
        else:
            risk_level = "MÍNIMO"
            recommendation = "Padrão de sono normal detectado"
        
        print(f"Nivel de risco: {risk_level}")
        print(f"Recomendacao: {recommendation}")
        
        # Salva resultado
        result = {
            'file_path': file_path,
            'timestamp': datetime.now().isoformat(),
            'total_segments': int(total_segments),
            'apneia_segments': int(apneia_segments),
            'apneia_percentage': float(apneia_percentage),
            'avg_probability': float(avg_probability),
            'final_prediction': final_prediction,
            'confidence': float(confidence),
            'risk_level': risk_level,
            'recommendation': recommendation
        }
        
        return result
        
    except Exception as e:
        print(f"ERRO durante analise: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Detecção de Apneia do Sono em Áudio')
    parser.add_argument('--file', '-f', required=True, help='Caminho para arquivo de áudio (.wav)')
    parser.add_argument('--model', '-m', default='models/best_model.h5', help='Caminho para modelo treinado')
    parser.add_argument('--save', '-s', action='store_true', help='Salvar resultado em arquivo')
    
    args = parser.parse_args()
    
    print("SISTEMA DE DETECCAO DE APNEIA DO SONO")
    print("=" * 60)
    print("AVISO: Este sistema e apenas para fins educacionais")
    print("   Nao substitui diagnostico medico profissional")
    print("=" * 60)
    
    # Faz predição
    result = predict_audio_file(args.file, args.model)
    
    if result and args.save:
        # Salva resultado
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/inference_{timestamp}.json"
        
        import json
        with open(filename, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"\nResultado salvo em: {filename}")
    
    print("\nAnalise concluida!")

if __name__ == "__main__":
    main()