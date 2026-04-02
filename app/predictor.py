"""
Módulo de predicción para el Diagnóstico Dermatológico.

Encapsula la carga del modelo desde S3 y la lógica de predicción.
"""

import os
import tempfile
import numpy as np
import pandas as pd
import joblib
import boto3
from typing import Optional


class DermatologyPredictor:
    """Predictor que carga el modelo desde S3 y realiza inferencias."""

    def __init__(self):
        self._artifact: Optional[dict] = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def version(self) -> Optional[str]:
        if self._artifact:
            return self._artifact.get("version", "unknown")
        return None

    def load_model_from_s3(self, bucket: str, key: str) -> None:
        """Descarga y carga el modelo desde un bucket S3."""
        print(f"Descargando modelo desde s3://{bucket}/{key}...")
        s3 = boto3.client("s3")

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            s3.download_fileobj(bucket, key, tmp)
            tmp_path = tmp.name

        try:
            self._artifact = joblib.load(tmp_path)
            self._loaded = True
            print(f"Modelo cargado exitosamente (v{self.version})")
        finally:
            os.unlink(tmp_path)

    def load_model_from_file(self, path: str) -> None:
        """Carga el modelo desde un archivo local (para testing)."""
        print(f"Cargando modelo desde: {path}")
        self._artifact = joblib.load(path)
        self._loaded = True
        print(f"Modelo cargado exitosamente (v{self.version})")

    def predict(self, features: dict) -> dict:
        """
        Realiza una predicción a partir de las features clínicas.

        Args:
            features: dict con las 34 variables clínicas

        Returns:
            dict con predicted_class, pathology_name, confidence, probabilities
        """
        if not self._loaded:
            raise RuntimeError("El modelo no ha sido cargado")

        model = self._artifact["model"]
        rfe_selector = self._artifact["rfe_selector"]
        feature_names = self._artifact["feature_names"]
        class_names = self._artifact["class_names"]

        # Construir DataFrame con el orden correcto de features
        input_data = pd.DataFrame([{name: features[name] for name in feature_names}])

        # Aplicar la transformación RFE (seleccionar las 15 features)
        X_transformed = rfe_selector.transform(input_data)

        # Predicción
        predicted_class = int(model.predict(X_transformed)[0])
        probabilities = model.predict_proba(X_transformed)[0]

        # Mapear probabilidades a nombres de clases
        prob_dict = {}
        for i, cls in enumerate(model.classes_):
            cls_name = class_names.get(int(cls), f"Clase {cls}")
            prob_dict[cls_name] = round(float(probabilities[i]), 4)

        # Confianza = probabilidad de la clase predicha
        predicted_idx = list(model.classes_).index(predicted_class)
        confidence = round(float(probabilities[predicted_idx]), 4)

        return {
            "predicted_class": predicted_class,
            "pathology_name": class_names.get(predicted_class, f"Clase {predicted_class}"),
            "confidence": confidence,
            "probabilities": prob_dict,
            "model_version": self.version,
        }


# Instancia singleton para reutilizar entre invocaciones Lambda
_predictor_instance: Optional[DermatologyPredictor] = None


def get_predictor() -> DermatologyPredictor:
    """Obtiene o crea la instancia singleton del predictor."""
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = DermatologyPredictor()
    return _predictor_instance
