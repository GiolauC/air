#!/usr/bin/env python3
"""
🚀 SETUP GIT E UPLOAD PARA REPOSITÓRIO
======================================

Script para inicializar repositório Git e fazer upload do projeto completo.

Uso: python git_setup.py
"""

import os
import subprocess
import sys
from datetime import datetime

def run_command(command, description=""):
    """Executa comando e mostra resultado"""
    try:
        print(f"🔄 {description}")
        print(f"   Executando: {command}")
        
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True, cwd=os.getcwd())
        
        if result.stdout.strip():
            print(f"   ✅ {result.stdout.strip()}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Erro: {e}")
        if e.stdout:
            print(f"   Stdout: {e.stdout}")
        if e.stderr:
            print(f"   Stderr: {e.stderr}")
        return False

def create_gitignore():
    """Cria arquivo .gitignore apropriado"""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg
MANIFEST

# Virtual environments
venv/
env/
ENV/
env.bak/
venv.bak/

# IDEs
.vscode/
.idea/
*.swp
*.swo
*~

# Jupyter Notebook
.ipynb_checkpoints

# Models (arquivos grandes)
*.h5
*.pkl
*.joblib

# Temporary files
*.tmp
*.temp
temp/
tmp/

# OS
.DS_Store
Thumbs.db

# Logs
*.log
logs/

# Data files (opcional - descomente se não quiser versionar)
# data/
# *.wav
# *.mp3
# *.flac

# Results (opcional - descomente se não quiser versionar resultados)
# results/*.png
# results/*.jpg
# results/*.pdf
"""
    
    with open('.gitignore', 'w', encoding='utf-8') as f:
        f.write(gitignore_content)
    
    print("✅ .gitignore criado")

def setup_git_repository():
    """Configura repositório Git local"""
    
    print("🔧 CONFIGURANDO REPOSITÓRIO GIT LOCAL")
    print("=" * 50)
    
    # Verificar se já é um repositório Git
    if os.path.exists('.git'):
        print("⚠️  Repositório Git já existe")
        response = input("Deseja reinicializar? (y/n): ").lower().strip()
        if response in ['y', 'yes', 's', 'sim']:
            run_command("rmdir /s /q .git", "Removendo repositório existente")
        else:
            print("Mantendo repositório existente")
            return True
    
    # Inicializar repositório
    if not run_command("git init", "Inicializando repositório Git"):
        return False
    
    # Criar .gitignore
    create_gitignore()
    
    # Configurar usuário (se necessário)
    print("\n🔧 Configurando usuário Git...")
    
    # Verificar se usuário já está configurado
    result = subprocess.run("git config user.name", shell=True, capture_output=True, text=True)
    if not result.stdout.strip():
        name = input("Digite seu nome para Git: ").strip()
        if name:
            run_command(f'git config user.name "{name}"', "Configurando nome")
    
    result = subprocess.run("git config user.email", shell=True, capture_output=True, text=True)
    if not result.stdout.strip():
        email = input("Digite seu email para Git: ").strip()
        if email:
            run_command(f'git config user.email "{email}"', "Configurando email")
    
    return True

def add_and_commit_files():
    """Adiciona arquivos e faz commit inicial"""
    
    print("\n📁 ADICIONANDO ARQUIVOS AO REPOSITÓRIO")
    print("=" * 50)
    
    # Adicionar todos os arquivos
    if not run_command("git add .", "Adicionando todos os arquivos"):
        return False
    
    # Verificar status
    run_command("git status", "Verificando status")
    
    # Commit inicial
    commit_message = f"🎉 Initial commit - Sistema de Detecção de Apneia do Sono - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    
    if not run_command(f'git commit -m "{commit_message}"', "Fazendo commit inicial"):
        return False
    
    print("✅ Commit inicial realizado com sucesso!")
    return True

def setup_remote_repository():
    """Configura repositório remoto"""
    
    print("\n🌐 CONFIGURANDO REPOSITÓRIO REMOTO")
    print("=" * 50)
    
    print("Para fazer upload para GitHub/GitLab, você precisa:")
    print("1. Criar um repositório vazio no GitHub/GitLab")
    print("2. Copiar a URL do repositório")
    print("3. Fornecer a URL aqui")
    
    print("\n📋 Exemplo de URLs:")
    print("   GitHub: https://github.com/seu-usuario/air.git")
    print("   GitLab: https://gitlab.com/seu-usuario/air.git")
    
    repo_url = input("\nDigite a URL do repositório remoto (ou ENTER para pular): ").strip()
    
    if not repo_url:
        print("⏭️  Pulando configuração do repositório remoto")
        return True
    
    # Adicionar remote origin
    if not run_command(f"git remote add origin {repo_url}", "Adicionando repositório remoto"):
        # Talvez já exista, tentar atualizar
        run_command(f"git remote set-url origin {repo_url}", "Atualizando URL do repositório remoto")
    
    # Fazer push
    print("\n🚀 Fazendo upload para repositório remoto...")
    
    # Tentar push
    if run_command("git push -u origin main", "Upload para branch main"):
        print("✅ Upload realizado com sucesso!")
        return True
    else:
        # Tentar com master se main falhar
        if run_command("git branch -M main", "Renomeando branch para main"):
            if run_command("git push -u origin main", "Upload para branch main"):
                print("✅ Upload realizado com sucesso!")
                return True
        
        print("❌ Erro no upload. Verifique:")
        print("   1. URL do repositório está correta")
        print("   2. Você tem permissões de escrita")
        print("   3. Repositório remoto existe e está vazio")
        return False

def show_repository_info():
    """Mostra informações do repositório"""
    
    print("\n📊 INFORMAÇÕES DO REPOSITÓRIO")
    print("=" * 50)
    
    # Status
    run_command("git status", "Status atual")
    
    # Log
    run_command("git log --oneline -5", "Últimos commits")
    
    # Remote
    run_command("git remote -v", "Repositórios remotos")
    
    # Estatísticas
    result = subprocess.run("git ls-files | wc -l", shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"📁 Arquivos versionados: {result.stdout.strip()}")

def main():
    """Função principal"""
    
    print("🚀 SETUP GIT E UPLOAD PARA REPOSITÓRIO")
    print("=" * 60)
    print("Este script vai:")
    print("1. Inicializar repositório Git local")
    print("2. Criar .gitignore apropriado")
    print("3. Fazer commit inicial")
    print("4. Configurar repositório remoto (opcional)")
    print("5. Fazer upload dos arquivos")
    
    # Verificar se estamos na pasta correta
    if not os.path.exists('src') or not os.path.exists('README.md'):
        print("❌ Execute este script na pasta raiz do projeto (onde está o README.md)")
        return
    
    response = input("\n🚀 Continuar com o setup? (y/n): ").lower().strip()
    if response not in ['y', 'yes', 's', 'sim']:
        print("Setup cancelado.")
        return
    
    # Passo 1: Setup repositório local
    if not setup_git_repository():
        print("❌ Erro na configuração do repositório local")
        return
    
    # Passo 2: Adicionar arquivos e commit
    if not add_and_commit_files():
        print("❌ Erro no commit inicial")
        return
    
    # Passo 3: Setup repositório remoto (opcional)
    setup_remote_repository()
    
    # Passo 4: Mostrar informações
    show_repository_info()
    
    print("\n🎉 SETUP CONCLUÍDO!")
    print("=" * 50)
    print("✅ Repositório Git configurado")
    print("✅ Arquivos commitados")
    print("✅ Pronto para desenvolvimento")
    
    print("\n📚 PRÓXIMOS PASSOS:")
    print("1. Verifique se o upload foi bem-sucedido no GitHub/GitLab")
    print("2. Atualize o README.md com a URL correta do repositório")
    print("3. Teste o clone em outro local:")
    print("   git clone <sua-url-do-repositorio>")
    
    print("\n🔧 COMANDOS ÚTEIS:")
    print("   git status          # Ver status")
    print("   git add .           # Adicionar mudanças")
    print("   git commit -m 'msg' # Fazer commit")
    print("   git push            # Enviar para remoto")
    print("   git pull            # Baixar do remoto")

if __name__ == "__main__":
    main()