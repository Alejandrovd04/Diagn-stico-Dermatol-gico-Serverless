"""
Tests de la API de Diagnóstico Dermatológico.

Usa TestClient de FastAPI para probar los endpoints sin servidor real.
"""

import os
import sys
import pytest
import json

# Ajustar path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

# Verificar que el modelo existe antes de importar la app
MODEL_PATH = os.path.join(PROJECT_DIR, "model", "model.joblib")
if not os.path.exists(MODEL_PATH):
    from model.train_model import main
    main()

from fastapi.testclient import TestClient
from app.main import app


# Ejemplo de datos válidos (primera fila del dataset)
VALID_INPUT = {
    "erythema": 2,
    "scaling": 2,
    "definite_borders": 0,
    "itching": 3,
    "koebner_phenomenon": 0,
    "polygonal_papules": 0,
    "follicular_papules": 0,
    "oral_mucosal_involvement": 0,
    "knee_and_elbow_involvement": 1,
    "scalp_involvement": 0,
    "family_history": 0,
    "melanin_incontinence": 0,
    "eosinophils_infiltrate": 0,
    "PNL_infiltrate": 0,
    "fibrosis_papillary_dermis": 0,
    "exocytosis": 3,
    "acanthosis": 2,
    "hyperkeratosis": 0,
    "parakeratosis": 0,
    "clubbing_rete_ridges": 0,
    "elongation_rete_ridges": 0,
    "thinning_suprapapillary_epidermis": 0,
    "spongiform_pustule": 0,
    "munro_microabcess": 0,
    "focal_hypergranulosis": 0,
    "disappearance_granular_layer": 0,
    "vacuolisation_damage_basal_layer": 0,
    "spongiosis": 3,
    "saw_tooth_appearance_retes": 0,
    "follicular_horn_plug": 0,
    "perifollicular_parakeratosis": 0,
    "inflammatory_mononuclear_infiltrate": 1,
    "band_like_infiltrate": 0,
    "age": 55,
}


@pytest.fixture
def client():
    """TestClient de FastAPI."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests para el endpoint /health."""

    def test_health_check(self, client):
        """Health check debe retornar 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data

    def test_model_loaded(self, client):
        """El modelo debe estar cargado."""
        response = client.get("/health")
        data = response.json()
        assert data["model_loaded"] is True
        assert data["model_version"] is not None


class TestPredictEndpoint:
    """Tests para el endpoint /predict."""

    def test_predict_valid_input(self, client):
        """Predicción con datos válidos debe retornar 200."""
        response = client.post("/predict", json=VALID_INPUT)
        assert response.status_code == 200

    def test_predict_response_structure(self, client):
        """La respuesta debe contener los campos esperados."""
        response = client.post("/predict", json=VALID_INPUT)
        data = response.json()

        assert "predicted_class" in data
        assert "pathology_name" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "model_version" in data

    def test_predict_class_range(self, client):
        """La clase predicha debe estar entre 1 y 6."""
        response = client.post("/predict", json=VALID_INPUT)
        data = response.json()
        assert data["predicted_class"] in [1, 2, 3, 4, 5, 6]

    def test_predict_confidence_range(self, client):
        """La confianza debe estar entre 0 y 1."""
        response = client.post("/predict", json=VALID_INPUT)
        data = response.json()
        assert 0 <= data["confidence"] <= 1

    def test_predict_probabilities(self, client):
        """Las probabilidades deben sumar ~1."""
        response = client.post("/predict", json=VALID_INPUT)
        data = response.json()
        total = sum(data["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_predict_missing_field(self, client):
        """Datos incompletos deben retornar 422."""
        incomplete = {k: v for k, v in VALID_INPUT.items() if k != "age"}
        response = client.post("/predict", json=incomplete)
        assert response.status_code == 422

    def test_predict_invalid_range(self, client):
        """Valores fuera de rango deben retornar 422."""
        invalid = VALID_INPUT.copy()
        invalid["erythema"] = 5  # Fuera de rango 0-3
        response = client.post("/predict", json=invalid)
        assert response.status_code == 422

    def test_predict_invalid_age(self, client):
        """Edad negativa debe retornar 422."""
        invalid = VALID_INPUT.copy()
        invalid["age"] = -1
        response = client.post("/predict", json=invalid)
        assert response.status_code == 422


class TestValidateLambda:
    """Tests para la Lambda de validación."""

    def test_valid_input(self):
        """Datos válidos deben pasar la validación."""
        from lambdas.validate.handler import handler
        event = {"body": VALID_INPUT, "request_id": "test-123"}
        result = handler(event, None)
        assert result["valid"] is True
        assert len(result["errors"]) == 0
        assert result["validated_data"] is not None

    def test_missing_fields(self):
        """Datos incompletos deben fallar la validación."""
        from lambdas.validate.handler import handler
        incomplete = {k: v for k, v in VALID_INPUT.items() if k != "age"}
        event = {"body": incomplete}
        result = handler(event, None)
        assert result["valid"] is False
        assert len(result["errors"]) > 0

    def test_invalid_range(self):
        """Valores fuera de rango deben fallar."""
        from lambdas.validate.handler import handler
        invalid = VALID_INPUT.copy()
        invalid["erythema"] = 5
        event = {"body": invalid}
        result = handler(event, None)
        assert result["valid"] is False

    def test_json_string_body(self):
        """Body como string JSON debe ser parseado correctamente."""
        from lambdas.validate.handler import handler
        event = {"body": json.dumps(VALID_INPUT)}
        result = handler(event, None)
        assert result["valid"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
