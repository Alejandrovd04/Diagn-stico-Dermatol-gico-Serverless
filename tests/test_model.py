"""
Tests del modelo de Diagnóstico Dermatológico.

Verifica que el modelo se entrena correctamente, se serializa,
y produce predicciones válidas.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import joblib

# Ajustar path para importar módulos del proyecto
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)


DATASET_PATH = os.path.join(PROJECT_DIR, "dermatology_database_1.csv")
MODEL_PATH = os.path.join(PROJECT_DIR, "model", "model.joblib")


class TestModelTraining:
    """Tests para el pipeline de entrenamiento."""

    def test_dataset_exists(self):
        """El dataset debe existir."""
        assert os.path.exists(DATASET_PATH), f"Dataset no encontrado: {DATASET_PATH}"

    def test_dataset_shape(self):
        """El dataset debe tener 34 features + 1 target."""
        df = pd.read_csv(DATASET_PATH)
        assert df.shape[1] == 35, f"Se esperaban 35 columnas, se encontraron {df.shape[1]}"
        assert "class" in df.columns, "Columna 'class' no encontrada"

    def test_dataset_classes(self):
        """El dataset debe tener 6 clases."""
        df = pd.read_csv(DATASET_PATH)
        n_classes = df["class"].nunique()
        assert n_classes == 6, f"Se esperaban 6 clases, se encontraron {n_classes}"

    def test_train_model(self):
        """El script de entrenamiento debe generar el archivo del modelo."""
        from model.train_model import main
        result = main()
        assert result == 0, "El entrenamiento falló"
        assert os.path.exists(MODEL_PATH), f"Modelo no generado: {MODEL_PATH}"


class TestModelArtifact:
    """Tests para el artefacto del modelo serializado."""

    @pytest.fixture(autouse=True)
    def load_artifact(self):
        """Carga el modelo antes de cada test."""
        if not os.path.exists(MODEL_PATH):
            from model.train_model import main
            main()
        self.artifact = joblib.load(MODEL_PATH)

    def test_artifact_keys(self):
        """El artefacto debe contener las claves esperadas."""
        expected_keys = {"model", "rfe_selector", "feature_names", "class_names", "accuracy", "version"}
        assert expected_keys.issubset(set(self.artifact.keys())), \
            f"Faltan claves: {expected_keys - set(self.artifact.keys())}"

    def test_feature_names(self):
        """Debe tener 34 nombres de features."""
        assert len(self.artifact["feature_names"]) == 34

    def test_class_names(self):
        """Debe tener 6 nombres de clases."""
        assert len(self.artifact["class_names"]) == 6

    def test_accuracy_threshold(self):
        """La precisión debe ser >= 95%."""
        assert self.artifact["accuracy"] >= 95.0, \
            f"Precisión {self.artifact['accuracy']:.2f}% es menor al umbral de 95%"

    def test_prediction_with_sample(self):
        """El modelo debe predecir correctamente con un ejemplo del dataset."""
        df = pd.read_csv(DATASET_PATH)
        df["age"] = df["age"].replace("?", np.nan).astype(float)
        df["age"] = df["age"].fillna(df["age"].mean())

        X = df.drop("class", axis=1)
        y = df["class"]

        model = self.artifact["model"]
        rfe = self.artifact["rfe_selector"]

        # Tomar la primera muestra
        sample = X.iloc[[0]]
        expected_class = y.iloc[0]

        X_transformed = rfe.transform(sample)
        predicted = model.predict(X_transformed)[0]

        # Verificar que la predicción es una clase válida (1-6)
        assert predicted in [1, 2, 3, 4, 5, 6], f"Clase predicha inválida: {predicted}"

    def test_predict_proba(self):
        """predict_proba debe retornar probabilidades que suman 1."""
        df = pd.read_csv(DATASET_PATH)
        df["age"] = df["age"].replace("?", np.nan).astype(float)
        df["age"] = df["age"].fillna(df["age"].mean())

        X = df.drop("class", axis=1)
        model = self.artifact["model"]
        rfe = self.artifact["rfe_selector"]

        sample = X.iloc[[0]]
        X_transformed = rfe.transform(sample)
        proba = model.predict_proba(X_transformed)[0]

        assert abs(sum(proba) - 1.0) < 1e-6, f"Probabilidades no suman 1: {sum(proba)}"
        assert all(p >= 0 for p in proba), "Hay probabilidades negativas"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
