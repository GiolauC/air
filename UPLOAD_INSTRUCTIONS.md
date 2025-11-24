# 🚀 INSTRUÇÕES PARA UPLOAD DO PROJETO

## ⚡ PASSOS RÁPIDOS (5 minutos)

### 1️⃣ **Verificar Projeto**
```bash
python check_project.py
```
- ✅ Deve mostrar "PROJETO COMPLETO E PRONTO PARA UPLOAD!"

### 2️⃣ **Criar Repositório no GitHub**
1. Vá para: https://github.com/new
2. Nome do repositório: `air` ou `sleep-apnea-detection`
3. Descrição: `Sistema de Detecção de Apneia do Sono usando CNN+LSTM`
4. ✅ Público
5. ❌ NÃO adicione README, .gitignore ou LICENSE (já temos)
6. Clique **"Create repository"**

### 3️⃣ **Configurar Git e Upload**
```bash
python git_setup.py
```
- Siga as instruções na tela
- Quando pedir URL do repositório, use: `https://github.com/SEU-USUARIO/air.git`

### 4️⃣ **Verificar Upload**
- Acesse seu repositório no GitHub
- Deve ter todos os arquivos listados
- README.md deve aparecer formatado na página principal

---

## 📋 CHECKLIST COMPLETO

### ✅ **Antes do Upload**
- [ ] `python check_project.py` passou
- [ ] Repositório GitHub criado
- [ ] Git configurado (nome e email)

### ✅ **Durante o Upload**
- [ ] `git init` executado
- [ ] Arquivos adicionados com `git add .`
- [ ] Commit inicial feito
- [ ] Remote origin configurado
- [ ] Push realizado com sucesso

### ✅ **Após o Upload**
- [ ] Repositório visível no GitHub
- [ ] README.md aparece formatado
- [ ] Todos os arquivos presentes
- [ ] Clone funciona: `git clone <sua-url>`

---

## 🛠️ COMANDOS MANUAIS (se necessário)

### **Setup Git Manual**
```bash
# Inicializar repositório
git init

# Configurar usuário
git config user.name "Seu Nome"
git config user.email "seu.email@exemplo.com"

# Adicionar arquivos
git add .

# Commit inicial
git commit -m "🎉 Initial commit - Sistema de Detecção de Apneia do Sono"

# Adicionar repositório remoto
git remote add origin https://github.com/SEU-USUARIO/air.git

# Upload
git branch -M main
git push -u origin main
```

### **Atualizar Projeto (depois)**
```bash
# Fazer mudanças nos arquivos...

# Adicionar mudanças
git add .

# Commit
git commit -m "📝 Descrição das mudanças"

# Upload
git push
```

---

## 🔧 SOLUÇÃO DE PROBLEMAS

### ❌ **"Modelo não encontrado"**
- Normal! Os modelos são gerados durante o treinamento
- Professores vão treinar o modelo ao executar o código

### ❌ **"Permission denied" no Git**
- Verifique se a URL do repositório está correta
- Certifique-se de que o repositório existe no GitHub
- Verifique suas credenciais do GitHub

### ❌ **"Repository not found"**
- Confirme que o repositório foi criado no GitHub
- Verifique se o nome do usuário na URL está correto
- Repositório deve ser público

### ❌ **Arquivos muito grandes**
- Arquivos .h5 (modelos) são ignorados pelo .gitignore
- Isso é normal - modelos são gerados durante uso

---

## 📚 APÓS O UPLOAD

### **Atualizar README.md**
1. Edite o README.md
2. Substitua `https://github.com/seu-usuario/air.git` pela URL real
3. Commit e push:
```bash
git add README.md
git commit -m "📝 Atualizar URL do repositório"
git push
```

### **Testar Clone**
```bash
# Em outra pasta, teste:
git clone https://github.com/SEU-USUARIO/air.git
cd air
python check_project.py
```

### **Compartilhar com Professores**
- URL do repositório: `https://github.com/SEU-USUARIO/air`
- Instruções para professores estão no README.md
- Demo do Google Colab: `Colab_Demo.ipynb`

---

## 🎯 URLS IMPORTANTES

### **Para Professores**
- **Repositório**: `https://github.com/SEU-USUARIO/air`
- **Google Colab**: Fazer upload do `Colab_Demo.ipynb`
- **Documentação**: README.md (página principal)

### **Para Desenvolvimento**
- **Clone**: `git clone https://github.com/SEU-USUARIO/air.git`
- **Issues**: `https://github.com/SEU-USUARIO/air/issues`
- **Releases**: `https://github.com/SEU-USUARIO/air/releases`

---

## 🎉 PRONTO!

Após seguir estes passos, seu projeto estará:
- ✅ **Versionado** com Git
- ✅ **Hospedado** no GitHub
- ✅ **Acessível** para professores
- ✅ **Documentado** completamente
- ✅ **Testado** e funcionando

**🏆 Sistema de Detecção de Apneia do Sono - Pronto para avaliação acadêmica!**