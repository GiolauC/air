#!/usr/bin/env python3
"""
🚀 SETUP AUTOMÁTICO - SISTEMA DE DETECÇÃO DE APNEIA DO SONO
===========================================================

Este script configura automaticamente todo o ambiente e executa
a primeira demonstração do sistema.

Uso: python setup.py
"""

import os
import sys
import subprocess
import time
from datetime import datetime

def print_header(title):
    """Imprime cabeçalho formatado"""
    print("\n" + "=" * 60)
    print(f"🩺 {title}")
    print("=" * 60)

def print_step(step, description):
    """Imprime passo do setup"""
    print(f"\n📋 PASSO {step}: {description}")
    print("-" * 50)

def run_command(command, description=""):
    """Executa comando e trata erros"""
    try:
        print(f"🔄 Executando: {command}")
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        if result.stdout:
            print(f"✅ {description} - Sucesso")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Erro: {e}")
        if e.stdout:
            print(f"Stdout: {e.stdout}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return False

def check_python_version():
    """Verifica versão do Python"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print(f"❌ Python {version.major}.{version.minor} não suportado")
        print("   Requer Python 3.7 ou superior")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
    return True

def install_requirements():
    """Instala dependências do requirements.txt"""
    print("📦 Instalando dependências...")
    
    if not os.path.exists('requirements.txt'):
        print("❌ Arquivo requirements.txt não encontrado!")
        return False
    
    # Atualiza pip primeiro
    run_command(f"{sys.executable} -m pip install --upgrade pip", "Atualizando pip")
    
    # Instala dependências
    success = run_command(f"{sys.executable} -m pip install -r requirements.txt", 
                         "Instalando dependências")
    
    if success:
        print("✅ Todas as dependências instaladas com sucesso!")
    
    return success

def verify_installation():
    """Verifica se as bibliotecas principais foram instaladas"""
    print("🔍 Verificando instalação...")
    
    libraries = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('tensorflow', 'TensorFlow'),
        ('librosa', 'Librosa'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn')
    ]
    
    all_ok = True
    
    for lib_name, display_name in libraries:
        try:
            __import__(lib_name)
            print(f"   ✅ {display_name}")
        except ImportError:
            print(f"   ❌ {display_name} - Não instalado")
            all_ok = False
    
    return all_ok

def create_directories():
    """Cria diretórios necessários"""
    print("📁 Criando diretórios...")
    
    directories = [
        'models',
        'results', 
        'data',
        'logs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"   ✅ {directory}/")
    
    return True

def run_initial_setup():
    """Executa configuração inicial"""
    print("⚙️ Executando configuração inicial...")
    
    # Vai para diretório src
    original_dir = os.getcwd()
    
    try:
        os.chdir('src')
        
        # Cria áudios de exemplo
        print("   🎵 Criando áudios de exemplo...")
        success = run_command(f"{sys.executable} download_sample_audios.py", 
                            "Criação de áudios")
        
        if not success:
            print("   ⚠️  Erro ao criar áudios, mas continuando...")
        
        # Volta ao diretório original
        os.chdir(original_dir)
        
        return True
        
    except Exception as e:
        print(f"   ❌ Erro na configuração: {e}")
        os.chdir(original_dir)
        return False

def run_first_training():
    """Executa primeiro treinamento"""
    print("🧠 Executando primeiro treinamento...")
    
    original_dir = os.getcwd()
    
    try:
        os.chdir('src')
        
        print("   ⏱️  Isso pode demorar 5-10 minutos...")
        success = run_command(f"{sys.executable} train.py", "Treinamento do modelo")
        
        os.chdir(original_dir)
        
        if success:
            print("   ✅ Modelo treinado com sucesso!")
            return True
        else:
            print("   ❌ Erro no treinamento")
            return False
            
    except Exception as e:
        print(f"   ❌ Erro no treinamento: {e}")
        os.chdir(original_dir)
        return False

def run_quick_test():
    """Executa teste rápido do sistema"""
    print("🧪 Executando teste rápido...")
    
    original_dir = os.getcwd()
    
    try:
        os.chdir('src')
        
        # Testa com áudio de exemplo
        test_files = [
            'sample_audios/audio_normal.wav',
            'sample_audios/audio_apneia.wav'
        ]
        
        for audio_file in test_files:
            if os.path.exists(audio_file):
                print(f"   🎵 Testando: {audio_file}")
                success = run_command(
                    f"{sys.executable} inference.py --file {audio_file}",
                    f"Teste com {audio_file}"
                )
                if not success:
                    print(f"   ⚠️  Erro no teste com {audio_file}")
            else:
                print(f"   ⚠️  Arquivo não encontrado: {audio_file}")
        
        os.chdir(original_dir)
        return True
        
    except Exception as e:
        print(f"   ❌ Erro nos testes: {e}")
        os.chdir(original_dir)
        return False

def show_final_instructions():
    """Mostra instruções finais"""
    print_header("SETUP CONCLUÍDO COM SUCESSO!")
    
    print("🎉 O sistema está pronto para uso!")
    print("\n📚 PRÓXIMOS PASSOS:")
    print("   1. Teste com seus áudios:")
    print("      cd src")
    print("      python inference.py --file seu_audio.wav")
    
    print("\n   2. Execute demonstração completa:")
    print("      cd src") 
    print("      python demo.py")
    
    print("\n   3. Explore os notebooks:")
    print("      jupyter notebook notebooks/")
    
    print("\n   4. Use dados reais do PhysioNet:")
    print("      cd src")
    print("      python download_physionet.py")
    
    print("\n📁 ARQUIVOS IMPORTANTES:")
    print("   - README.md: Documentação principal")
    print("   - DOCUMENTATION.md: Documentação técnica")
    print("   - src/: Código-fonte")
    print("   - models/: Modelos treinados")
    print("   - notebooks/: Análises Jupyter")
    
    print("\n⚠️  LEMBRETE IMPORTANTE:")
    print("   Este sistema é apenas para fins educacionais!")
    print("   NÃO substitui diagnóstico médico profissional.")

def main():
    """Função principal do setup"""
    
    print_header("SETUP AUTOMÁTICO DO SISTEMA")
    print("🎯 Este script configura automaticamente todo o ambiente")
    print("⏱️  Tempo estimado: 10-15 minutos")
    print("🔧 Inclui: instalação, configuração, treinamento e testes")
    
    # Pergunta se quer continuar
    response = input("\n🚀 Iniciar setup automático? (y/n): ").lower().strip()
    if response not in ['y', 'yes', 's', 'sim']:
        print("Setup cancelado.")
        return
    
    start_time = datetime.now()
    
    # PASSO 1: Verificar Python
    print_step(1, "VERIFICAÇÃO DO PYTHON")
    if not check_python_version():
        print("❌ Setup interrompido - versão do Python incompatível")
        return
    
    # PASSO 2: Instalar dependências
    print_step(2, "INSTALAÇÃO DE DEPENDÊNCIAS")
    if not install_requirements():
        print("❌ Setup interrompido - erro na instalação")
        return
    
    # PASSO 3: Verificar instalação
    print_step(3, "VERIFICAÇÃO DA INSTALAÇÃO")
    if not verify_installation():
        print("❌ Setup interrompido - bibliotecas não instaladas corretamente")
        return
    
    # PASSO 4: Criar diretórios
    print_step(4, "CRIAÇÃO DE DIRETÓRIOS")
    create_directories()
    
    # PASSO 5: Configuração inicial
    print_step(5, "CONFIGURAÇÃO INICIAL")
    run_initial_setup()
    
    # PASSO 6: Primeiro treinamento
    print_step(6, "PRIMEIRO TREINAMENTO")
    training_success = run_first_training()
    
    # PASSO 7: Teste rápido
    if training_success:
        print_step(7, "TESTE RÁPIDO DO SISTEMA")
        run_quick_test()
    
    # Tempo total
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds()
    
    print(f"\n⏱️  Tempo total do setup: {total_time:.1f} segundos")
    
    # Instruções finais
    show_final_instructions()

if __name__ == "__main__":
    main()