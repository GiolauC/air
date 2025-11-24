#!/usr/bin/env python3
"""
🩺 DEMO COMPLETO - SISTEMA DE DETECÇÃO DE APNEIA DO SONO
========================================================

Este script demonstra todas as funcionalidades do sistema:
1. Criação de áudios de exemplo
2. Treinamento do modelo
3. Avaliação da performance
4. Teste com áudios de exemplo
5. Geração de relatórios

Uso: python demo.py
"""

import os
import sys
import time
from datetime import datetime

# Adiciona src ao path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def print_header(title):
    """Imprime cabeçalho formatado"""
    print("\n" + "=" * 60)
    print(f"🩺 {title}")
    print("=" * 60)

def print_step(step, description):
    """Imprime passo da demonstração"""
    print(f"\n📋 PASSO {step}: {description}")
    print("-" * 50)

def wait_for_user():
    """Aguarda confirmação do usuário"""
    input("\n⏸️  Pressione ENTER para continuar...")

def run_demo():
    """Executa demonstração completa do sistema"""
    
    print_header("DEMONSTRAÇÃO COMPLETA DO SISTEMA")
    print("🎯 Este demo mostra todas as funcionalidades do sistema")
    print("⏱️  Tempo estimado: 10-15 minutos")
    print("📊 Inclui: criação de dados, treinamento, avaliação e testes")
    
    # Pergunta se quer continuar
    response = input("\n🚀 Iniciar demonstração completa? (y/n): ").lower().strip()
    if response not in ['y', 'yes', 's', 'sim']:
        print("Demo cancelado.")
        return
    
    start_time = datetime.now()
    
    # PASSO 1: Criar áudios de exemplo
    print_step(1, "CRIAÇÃO DE ÁUDIOS DE EXEMPLO")
    print("Criando 3 áudios sintéticos para demonstração...")
    
    try:
        from download_sample_audios import create_sample_audios
        create_sample_audios()
        print("✅ Áudios de exemplo criados com sucesso!")
    except Exception as e:
        print(f"❌ Erro ao criar áudios: {e}")
        return
    
    wait_for_user()
    
    # PASSO 2: Treinamento do modelo
    print_step(2, "TREINAMENTO DO MODELO")
    print("Treinando modelo CNN+LSTM com dataset sintético...")
    
    try:
        from train import main as train_main
        train_main()
        print("✅ Modelo treinado com sucesso!")
    except Exception as e:
        print(f"❌ Erro no treinamento: {e}")
        return
    
    wait_for_user()
    
    # PASSO 3: Avaliação do modelo
    print_step(3, "AVALIAÇÃO DA PERFORMANCE")
    print("Gerando métricas detalhadas e visualizações...")
    
    try:
        from evaluate import evaluate_model
        metrics = evaluate_model()
        print("✅ Avaliação concluída!")
        
        if metrics:
            print(f"\n📊 RESUMO DAS MÉTRICAS:")
            print(f"   🎯 Acurácia: {metrics['accuracy']:.1%}")
            print(f"   🎯 Precisão: {metrics['precision']:.1%}")
            print(f"   🎯 Recall: {metrics['recall']:.1%}")
            print(f"   🎯 F1-Score: {metrics['f1_score']:.1%}")
            print(f"   🎯 AUC-ROC: {metrics['auc_roc']:.3f}")
            
    except Exception as e:
        print(f"❌ Erro na avaliação: {e}")
        return
    
    wait_for_user()
    
    # PASSO 4: Teste com áudios de exemplo
    print_step(4, "TESTE COM ÁUDIOS DE EXEMPLO")
    print("Testando modelo com os 3 áudios criados...")
    
    test_files = [
        'sample_audios/audio_normal.wav',
        'sample_audios/audio_apneia.wav', 
        'sample_audios/audio_misto.wav'
    ]
    
    try:
        from inference import predict_audio_file
        
        results = []
        
        for i, audio_file in enumerate(test_files):
            print(f"\n🎵 Testando {i+1}/3: {audio_file}")
            
            if os.path.exists(audio_file):
                result = predict_audio_file(audio_file, 'models/best_model.h5')
                if result:
                    results.append(result)
                    print(f"   ✅ Resultado: {result['final_prediction']}")
                    print(f"   📊 Confiança: {result['confidence']:.1f}%")
                else:
                    print(f"   ❌ Erro ao processar {audio_file}")
            else:
                print(f"   ⚠️  Arquivo não encontrado: {audio_file}")
        
        print(f"\n📋 RESUMO DOS TESTES:")
        for result in results:
            filename = os.path.basename(result['file_path'])
            prediction = result['final_prediction']
            confidence = result['confidence']
            print(f"   📄 {filename}: {prediction} ({confidence:.1f}%)")
            
    except Exception as e:
        print(f"❌ Erro nos testes: {e}")
    
    wait_for_user()
    
    # PASSO 5: Relatório final
    print_step(5, "RELATÓRIO FINAL")
    
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    
    print("📊 DEMONSTRAÇÃO CONCLUÍDA COM SUCESSO!")
    print(f"⏱️  Tempo total: {total_time:.1f} segundos")
    
    print(f"\n📁 ARQUIVOS GERADOS:")
    
    # Lista arquivos criados
    files_to_check = [
        ('models/best_model.h5', 'Melhor modelo treinado'),
        ('models/final_model.h5', 'Modelo final'),
        ('results/training_history.csv', 'Histórico de treinamento'),
        ('results/training_results.json', 'Resultados do treinamento'),
        ('results/evaluation_metrics.json', 'Métricas de avaliação'),
        ('results/confusion_matrix.png', 'Matriz de confusão'),
        ('results/training_curves.png', 'Curvas de treinamento'),
        ('sample_audios/audio_normal.wav', 'Áudio normal'),
        ('sample_audios/audio_apneia.wav', 'Áudio com apneia'),
        ('sample_audios/audio_misto.wav', 'Áudio misto')
    ]
    
    for file_path, description in files_to_check:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024  # KB
            print(f"   ✅ {file_path} ({size:.1f} KB) - {description}")
        else:
            print(f"   ❌ {file_path} - {description}")
    
    print(f"\n🎉 SISTEMA PRONTO PARA USO!")
    print("=" * 60)
    
    print(f"\n🚀 PRÓXIMOS PASSOS:")
    print("   1. Teste com seus próprios áudios:")
    print("      python inference.py --file seu_audio.wav")
    print("   2. Explore os notebooks Jupyter:")
    print("      jupyter notebook notebooks/")
    print("   3. Use dados reais do PhysioNet:")
    print("      python download_physionet.py")
    print("      python train_physionet.py")
    
    print(f"\n⚠️  LEMBRETE IMPORTANTE:")
    print("   Este sistema é apenas para fins educacionais!")
    print("   NÃO substitui diagnóstico médico profissional.")
    print("   Sempre consulte um especialista em medicina do sono.")
    
    print(f"\n📚 DOCUMENTAÇÃO:")
    print("   - README.md: Documentação completa")
    print("   - notebooks/: Análises detalhadas")
    print("   - src/: Código-fonte comentado")

def quick_demo():
    """Demonstração rápida (apenas testes)"""
    
    print_header("DEMONSTRAÇÃO RÁPIDA")
    print("🎯 Testa o sistema com áudios pré-existentes")
    print("⏱️  Tempo estimado: 2-3 minutos")
    
    # Verifica se modelo existe
    if not os.path.exists('models/best_model.h5'):
        print("❌ Modelo não encontrado!")
        print("Execute primeiro o treinamento: python train.py")
        return
    
    # Verifica se áudios existem
    if not os.path.exists('sample_audios/audio_normal.wav'):
        print("📥 Criando áudios de exemplo...")
        try:
            from download_sample_audios import create_sample_audios
            create_sample_audios()
        except Exception as e:
            print(f"❌ Erro ao criar áudios: {e}")
            return
    
    # Testa áudios
    print("🧪 Testando modelo com áudios de exemplo...")
    
    test_files = [
        ('sample_audios/audio_normal.wav', 'Normal'),
        ('sample_audios/audio_apneia.wav', 'Apneia'),
        ('sample_audios/audio_misto.wav', 'Misto')
    ]
    
    try:
        from inference import predict_audio_file
        
        print(f"\n📊 RESULTADOS DOS TESTES:")
        print("-" * 40)
        
        for audio_file, expected in test_files:
            if os.path.exists(audio_file):
                result = predict_audio_file(audio_file, 'models/best_model.h5')
                if result:
                    prediction = result['final_prediction']
                    confidence = result['confidence']
                    risk = result['risk_level']
                    
                    print(f"🎵 {expected}:")
                    print(f"   Resultado: {prediction}")
                    print(f"   Confiança: {confidence:.1f}%")
                    print(f"   Risco: {risk}")
                    print()
        
        print("✅ Demonstração rápida concluída!")
        
    except Exception as e:
        print(f"❌ Erro nos testes: {e}")

def main():
    """Função principal"""
    
    print("🩺 SISTEMA DE DETECÇÃO DE APNEIA DO SONO")
    print("=" * 60)
    print("Escolha o tipo de demonstração:")
    print("1. Demonstração completa (10-15 min)")
    print("2. Demonstração rápida (2-3 min)")
    print("3. Sair")
    
    choice = input("\nEscolha uma opção (1-3): ").strip()
    
    if choice == '1':
        run_demo()
    elif choice == '2':
        quick_demo()
    elif choice == '3':
        print("Saindo...")
    else:
        print("Opção inválida!")

if __name__ == "__main__":
    main()