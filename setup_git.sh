#!/bin/bash

echo "Configurando repositório Git..."

# Remove trava anterior se existir
rm -f .git/index.lock

# Verifica se git já está iniciado
if [ ! -d ".git" ]; then
    git init
fi

# Garante que o .gitignore existe (embora já tenhamos criado)
if [ ! -f ".gitignore" ]; then
    echo "Criando .gitignore..."
    echo "venv/" > .gitignore
    echo "__pycache__/" >> .gitignore
    echo "*.pyc" >> .gitignore
fi

echo "Adicionando arquivos..."
git add .

# Tenta fazer o commit
if git commit -m "Upload inicial: Modelo de Previsão de Enchentes (40 módulos + Visualização)"; then
    echo "Commit realizado com sucesso."
else
    echo "Se o commit falhou, verifique se você configurou seu usuário:"
    echo '  git config --global user.name "Seu Nome"'
    echo '  git config --global user.email "seu@email.com"'
    exit 1
fi

# Configura branch main
git branch -M main

# Configura remote (remove se já existir para evitar erro)
git remote remove origin 2> /dev/null
git remote add origin https://github.com/luiztiagowilcke38/EnchentesRedesNeurais

echo "--------------------------------------------------------"
echo "Tudo pronto! Para enviar para o GitHub, execute o comando (irá pedir senha/token):"
echo ""
echo "git push -u origin main"
echo "--------------------------------------------------------"
