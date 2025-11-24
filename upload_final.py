import os
import subprocess
import sys

def run_git_command(cmd):
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {cmd}")
        if result.stdout.strip():
            print(f"   {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {cmd}")
        if e.stderr:
            print(f"   Erro: {e.stderr.strip()}")
        return False

print("🚀 UPLOAD PARA GITHUB - https://github.com/GiolauC/air.git")
print("=" * 60)

# 1. Verificar se estamos na pasta correta
if not os.path.exists('README.md') or not os.path.exists('src'):
    print("❌ Execute este script na pasta raiz do projeto")
    sys.exit(1)

# 2. Inicializar Git
print("\n📋 1. Inicializando repositório Git...")
run_git_command("git init")

# 3. Criar .gitignore
print("\n📋 2. Criando .gitignore...")
gitignore_content = """__pycache__/
*.py[cod]
*.pyc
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

# Virtual environments
venv/
env/
ENV/

# IDEs
.vscode/
.idea/
*.swp
*.swo

# Jupyter
.ipynb_checkpoints

# Models (large files)
*.h5
*.pkl
*.joblib

# OS
.DS_Store
Thumbs.db

# Logs
*.log
logs/

# Temporary
*.tmp
temp/
"""

with open('.gitignore', 'w', encoding='utf-8') as f:
    f.write(gitignore_content)
print("✅ .gitignore criado")

# 4. Configurar usuário Git
print("\n📋 3. Configurando usuário Git...")
run_git_command('git config user.name "GiolauC"')
run_git_command('git config user.email "giolau@example.com"')

# 5. Adicionar arquivos
print("\n📋 4. Adicionando arquivos...")
run_git_command("git add .")

# 6. Commit inicial
print("\n📋 5. Fazendo commit inicial...")
run_git_command('git commit -m "🎉 Initial commit - Sistema de Detecção de Apneia do Sono"')

# 7. Adicionar remote
print("\n📋 6. Conectando ao repositório GitHub...")
run_git_command("git remote add origin https://github.com/GiolauC/air.git")

# 8. Renomear branch
print("\n📋 7. Configurando branch main...")
run_git_command("git branch -M main")

# 9. Push
print("\n📋 8. Fazendo upload...")
if run_git_command("git push -u origin main"):
    print("\n🎉 UPLOAD CONCLUÍDO COM SUCESSO!")
    print("✅ Todos os arquivos foram enviados para:")
    print("   https://github.com/GiolauC/air")
    
    print("\n📚 PRÓXIMOS PASSOS:")
    print("1. Acesse: https://github.com/GiolauC/air")
    print("2. Verifique se todos os arquivos estão lá")
    print("3. O README deve aparecer formatado")
    print("4. Teste o clone: git clone https://github.com/GiolauC/air.git")
    
else:
    print("\n❌ ERRO NO UPLOAD")
    print("Possíveis causas:")
    print("- Repositório não existe no GitHub")
    print("- Sem permissão de escrita")
    print("- Problemas de autenticação")
    print("\nVerifique se o repositório https://github.com/GiolauC/air existe")

print("\n" + "=" * 60)