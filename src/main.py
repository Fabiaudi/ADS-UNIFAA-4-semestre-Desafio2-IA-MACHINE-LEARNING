# src/main.py

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import matplotlib.pyplot as plt
import seaborn as sns


def main():
    # 1) Carregar dataset
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    X = df.drop('target', axis=1)
    y = df['target']

    # 2) Treino / Teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3) Escalonamento
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4) Modelo de Rede Neural
    model = keras.Sequential([
        layers.Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        layers.Dense(8, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # 5) Treinamento
    history = model.fit(
        X_train_scaled,
        y_train,
        epochs=30,
        batch_size=16,
        validation_split=0.2,
        verbose=0
    )

    # 6) Avaliação
    y_pred = (model.predict(X_test_scaled) > 0.5).astype("int32")

    acc = accuracy_score(y_test, y_pred)
    print("\nAcurácia da rede neural:", acc)

    print("\nRelatório de Classificação:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("\nMatriz de Confusão:\n", cm)

    # 7) Plot da matriz
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Maligno", "Benigno"],
        yticklabels=["Maligno", "Benigno"]
    )
    plt.title("Matriz de Confusão - Rede Neural")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
