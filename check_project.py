#!/usr/bin/env python3
"""
✅ VERIFICAÇÃO FINAL DO PROJETO
===============================

Script para verificar se o projeto está completo e pronto para upload.

Uso: python check_project.py
"""

import os
import sys

def check_file_exists(filepath, description):
    """Verifica se arquivo existe"""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath) / 1024  # KB
        print(f"   ✅ {filepath} ({size:.1f} KB) - {description}")
        return True
    else:
        print(f"   ❌ {filepath} - {description} - FALTANDO")
        return False

def check_directory_exists(dirpath, description):
    """Verifica se diretório existe"""
    if os.path.isdir(dirpath):
        files = len([f for f in os.listdir(dirpath) if os.path.isfile(os.path.join(dirpath, f))])
        print(f"   ✅ {dirpath}/ ({files} arquivos) - {description}")
        return True
    else:
        print(f"   ❌ {dirpath}/ - {description} - FALTANDO")
        return False

def check_python_syntax(filepath):
    """Verifica sintaxe Python"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            compile(f.read(), filepath, 'exec')
        return True
    except SyntaxError as e:
        print(f"   ⚠️  {filepath} - Erro de sintaxe: {e}")
        return False
    except Exception as e:
        print(f"   ⚠️  {filepath} - Erro: {e}")
        return False

def main():
    """Verificação completa do projeto"""
    
    print("✅ VERIFICAÇÃO FINAL DO PROJETO")
    print("=" * 60)
    print("Verificando se todos os arquivos estão presentes e corretos...")
    
    all_ok = True
    
    # 1. Arquivos principais
    print("\n📄 ARQUIVOS PRINCIPAIS:")
    required_files = [
        ('README.md', 'Documentação principal'),
        ('requirements.txt', 'Dependências Python'),
        ('DOCUMENTATION.md', 'Documentação técnica'),
        ('PROJECT_SUMMARY.md', 'Resumo executivo'),
        ('setup.py', 'Script de instalação automática'),
        ('test_system.py', 'Testes do sistema'),
        ('git_setup.py', 'Script de configuração Git'),
        ('Colab_Demo.ipynb', 'Notebook para Google Colab')
    ]
    
    for filepath, description in required_files:
        if not check_file_exists(filepath, description):
            all_ok = False
    
    # 2. Código-fonte
    print("\n🐍 CÓDIGO-FONTE (src/):")
    src_files = [
        ('src/preprocessing.py', 'Pré-processamento de áudio'),
        ('src/feature_extraction.py', 'Extração de características'),
        ('src/dataset_loader.py', 'Carregamento de dados'),
        ('src/model.py', 'Modelo CNN+LSTM'),
        ('src/train.py', 'Script de treinamento'),
        ('src/inference.py', 'Sistema de inferência'),
        ('src/evaluate.py', 'Avaliação do modelo'),
        ('src/demo.py', 'Demonstração completa'),
        ('src/download_sample_audios.py', 'Criação de áudios exemplo'),
        ('src/download_physionet.py', 'Download dados PhysioNet'),
        ('src/train_physionet.py', 'Treinamento com dados reais')
    ]
    
    for filepath, description in src_files:
        if not check_file_exists(filepath, description):
            all_ok = False
        else:
            # Verificar sintaxe Python
            if not check_python_syntax(filepath):
                all_ok = False
    
    # 3. Notebooks
    print("\n📓 NOTEBOOKS:")
    notebook_files = [
        ('notebooks/EDA.ipynb', 'Análise exploratória'),
        ('notebooks/training_results.ipynb', 'Resultados do treinamento')
    ]
    
    for filepath, description in notebook_files:
        if not check_file_exists(filepath, description):
            all_ok = False
    
    # 4. Diretórios
    print("\n📁 DIRETÓRIOS:")
    required_dirs = [
        ('src', 'Código-fonte principal'),
        ('notebooks', 'Notebooks Jupyter'),
        ('models', 'Modelos treinados'),
        ('results', 'Resultados e métricas')
    ]
    
    for dirpath, description in required_dirs:
        if not check_directory_exists(dirpath, description):
            all_ok = False
    
    # 5. Verificações especiais
    print("\n🔍 VERIFICAÇÕES ESPECIAIS:")
    
    # Verificar se requirements.txt tem conteúdo
    if os.path.exists('requirements.txt'):
        with open('requirements.txt', 'r') as f:
            content = f.read().strip()
            if content:
                lines = len([line for line in content.split('\n') if line.strip() and not line.startswith('#')])
                print(f"   ✅ requirements.txt tem {lines} dependências")
            else:
                print("   ❌ requirements.txt está vazio")
                all_ok = False
    
    # Verificar se README tem conteúdo substancial
    if os.path.exists('README.md'):
        with open('README.md', 'r', encoding='utf-8') as f:
            content = f.read()
            if len(content) > 5000:  # Pelo menos 5KB
                print(f"   ✅ README.md tem {len(content)} caracteres (completo)")
            else:
                print(f"   ⚠️  README.md tem apenas {len(content)} caracteres (pode estar incompleto)")
    
    # Verificar estrutura dos notebooks
    for notebook in ['notebooks/EDA.ipynb', 'notebooks/training_results.ipynb']:
        if os.path.exists(notebook):
            with open(notebook, 'r', encoding='utf-8') as f:
                content = f.read()
                if '"cells"' in content and len(content) > 1000:
                    print(f"   ✅ {notebook} parece ser um notebook válido")
                else:
                    print(f"   ⚠️  {notebook} pode estar corrompido ou vazio")
    
    # 6. Estatísticas do projeto
    print("\n📊 ESTATÍSTICAS DO PROJETO:")
    
    # Contar arquivos Python
    python_files = []
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))
    
    print(f"   📈 Arquivos Python: {len(python_files)}")
    
    # Contar linhas de código
    total_lines = 0
    for py_file in python_files:
        try:
            with open(py_file, 'r', encoding='utf-8') as f:
                lines = len(f.readlines())
                total_lines += lines
        except:
            pass
    
    print(f"   📈 Linhas de código: {total_lines:,}")
    
    # Tamanho total do projeto
    total_size = 0
    for root, dirs, files in os.walk('.'):
        for file in files:
            try:
                filepath = os.path.join(root, file)
                total_size += os.path.getsize(filepath)
            except:
                pass
    
    print(f"   📈 Tamanho total: {total_size / (1024*1024):.1f} MB")
    
    # 7. Resultado final
    print("\n" + "=" * 60)
    
    if all_ok:
        print("🎉 PROJETO COMPLETO E PRONTO PARA UPLOAD!")
        print("✅ Todos os arquivos necessários estão presentes")
        print("✅ Sintaxe Python verificada")
        print("✅ Estrutura do projeto correta")
        
        print("\n🚀 PRÓXIMOS PASSOS:")
        print("1. Execute: python git_setup.py")
        print("2. Crie repositório no GitHub/GitLab")
        print("3. Faça o upload dos arquivos")
        print("4. Teste o clone em outro local")
        
        print("\n📋 CHECKLIST FINAL:")
        print("   ✅ Projeto verificado")
        print("   ⏳ Criar repositório remoto")
        print("   ⏳ Fazer upload")
        print("   ⏳ Testar clone")
        print("   ⏳ Atualizar URLs no README")
        
    else:
        print("❌ PROJETO INCOMPLETO!")
        print("⚠️  Alguns arquivos estão faltando ou com problemas")
        print("🔧 Corrija os problemas listados acima antes do upload")
        
        print("\n🛠️  AÇÕES NECESSÁRIAS:")
        print("1. Corrija os arquivos faltando/com erro")
        print("2. Execute novamente: python check_project.py")
        print("3. Quando tudo estiver OK, execute: python git_setup.py")
    
    print("\n📚 DOCUMENTAÇÃO DISPONÍVEL:")
    print("   - README.md: Guia completo do usuário")
    print("   - DOCUMENTATION.md: Documentação técnica")
    print("   - PROJECT_SUMMARY.md: Resumo executivo")
    print("   - Colab_Demo.ipynb: Demo para Google Colab")
    
    return all_ok

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)