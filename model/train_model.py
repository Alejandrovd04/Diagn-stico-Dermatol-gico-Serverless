"""
Script de entrenamiento y exportación del modelo de Diagnóstico Dermatológico.

Entrena un modelo LogisticRegression con selección de variables Wrapper (RFE)
sobre el dataset dermatology_database_1.csv y lo serializa para producción.

Uso:
    python model/train_model.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib


# Mapeo de clases numéricas a nombres de patologías dermatológicas
CLASS_NAMES = {
    1: "Psoriasis",
    2: "Dermatitis Seborreica",
    3: "Liquen Plano",
    4: "Pitiriasis Rosada",
    5: "Dermatitis Crónica",
    6: "Pitiriasis Rubra Pilaris",
}

# Directorio del script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_PATH = os.path.join(PROJECT_DIR, "dermatology_database_1.csv")
MODEL_OUTPUT_PATH = os.path.join(SCRIPT_DIR, "model.joblib")


def load_and_clean_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Carga y limpia el dataset dermatológico."""
    print(f"Cargando dataset desde: {path}")
    df = pd.read_csv(path)

    # Tratar '?' como NaN y convertir la columna age a numérico
    df["age"] = df["age"].replace("?", np.nan).astype(float)
    df["age"] = df["age"].fillna(df["age"].mean())

    X = df.drop("class", axis=1)
    y = df["class"]

    print(f"  -> {X.shape[0]} muestras, {X.shape[1]} variables clínicas")
    print(f"  -> {y.nunique()} clases: {sorted(y.unique())}")

    return X, y


def select_features_wrapper(
    X: pd.DataFrame, y: pd.Series, n_features: int = 15
) -> tuple[RFE, np.ndarray]:
    """Selección de variables tipo Wrapper usando RFE con DecisionTree."""
    print(f"\nSelección Wrapper (RFE): {X.shape[1]} -> {n_features} variables...")

    estimador = DecisionTreeClassifier(random_state=42)
    selector = RFE(estimator=estimador, n_features_to_select=n_features, step=1)
    X_selected = selector.fit_transform(X, y)

    selected_names = X.columns[selector.support_].tolist()
    print(f"  -> Variables seleccionadas: {selected_names}")

    return selector, X_selected


def train_model(
    X: np.ndarray, y: pd.Series
) -> tuple[LogisticRegression, float]:
    """Entrena Logistic Regression y evalúa con 10-fold CV."""
    print("\nEntrenando LogisticRegression...")

    model = LogisticRegression(max_iter=10000, random_state=42)

    # Validación cruzada 10-fold estratificada
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    accuracy = scores.mean() * 100

    print(f"  -> Precisión media (10-fold CV): {accuracy:.2f}%")
    print(f"  -> Desviación estándar: {scores.std() * 100:.2f}%")

    # Entrenar el modelo final con todos los datos
    model.fit(X, y)
    print("  -> Modelo final entrenado con todos los datos")

    return model, accuracy


def save_model(
    model: LogisticRegression,
    rfe_selector: RFE,
    feature_names: list[str],
    accuracy: float,
    output_path: str,
):
    """Serializa el modelo y sus metadatos."""
    artifact = {
        "model": model,
        "rfe_selector": rfe_selector,
        "feature_names": feature_names,
        "class_names": CLASS_NAMES,
        "accuracy": accuracy,
        "version": "1.0.0",
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(artifact, output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nModelo guardado en: {output_path} ({size_mb:.2f} MB)")


def main():
    print("=" * 60)
    print("DIAGNÓSTICO DERMATOLÓGICO - Entrenamiento del Modelo")
    print("=" * 60)

    # 1. Cargar datos
    X, y = load_and_clean_data(DATASET_PATH)

    # 2. Selección de features (Wrapper)
    rfe_selector, X_wrapper = select_features_wrapper(X, y, n_features=15)

    # 3. Entrenar modelo
    model, accuracy = train_model(X_wrapper, y)

    # 4. Guardar artefacto
    save_model(
        model=model,
        rfe_selector=rfe_selector,
        feature_names=X.columns.tolist(),
        accuracy=accuracy,
        output_path=MODEL_OUTPUT_PATH,
    )

    print("\n✓ Pipeline completado exitosamente")
    print(f"  Modelo: LogisticRegression + Wrapper (15 features)")
    print(f"  Precisión: {accuracy:.2f}%")
    print(f"  Artefacto: {MODEL_OUTPUT_PATH}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
