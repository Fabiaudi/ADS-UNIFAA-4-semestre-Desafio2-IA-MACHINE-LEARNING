# Rede Neural Artificial para Classificação – Breast Cancer Wisconsin

Este projeto implementa uma Rede Neural Artificial (ANN) com TensorFlow e Keras para classificar tumores de mama como **benignos** ou **malignos**.

## 🎯 Objetivo
Treinar uma rede neural com:
- Pelo menos **duas camadas ocultas**
- Ativação ReLU nas camadas ocultas
- Sigmoid na camada de saída
- Problema de classificação binária

## 📊 Dataset
Utilizamos o **Breast Cancer Wisconsin**, disponível no scikit-learn.

## 🧪 Etapas do projeto
- Carregamento e análise exploraória
- Pré-processamento com StandardScaler
- Treino da rede neural
- Avaliação no conjunto de teste
- Relatório + matriz de confusão

## 🧠 Arquitetura
- Dense(16) – ReLU  
- Dense(8) – ReLU  
- Dense(1) – Sigmoid  

## ✔️ Resultado
Acurácia aproximada: **~97%**

## ▶️ Como rodar
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/main.py