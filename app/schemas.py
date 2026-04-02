"""
Schemas Pydantic para la API de Diagnóstico Dermatológico.

Define los modelos de request/response para el endpoint de predicción.
"""

from pydantic import BaseModel, Field
from typing import Optional


class PredictionRequest(BaseModel):
    """
    Request con las 34 variables clínicas e histopatológicas.
    Cada variable clínica (excepto age) toma valores de 0 a 3.
    """

    erythema: int = Field(..., ge=0, le=3)
    scaling: int = Field(..., ge=0, le=3)
    definite_borders: int = Field(..., ge=0, le=3)
    itching: int = Field(..., ge=0, le=3)
    koebner_phenomenon: int = Field(..., ge=0, le=3)
    polygonal_papules: int = Field(..., ge=0, le=3)
    follicular_papules: int = Field(..., ge=0, le=3)
    oral_mucosal_involvement: int = Field(..., ge=0, le=3)
    knee_and_elbow_involvement: int = Field(..., ge=0, le=3)
    scalp_involvement: int = Field(..., ge=0, le=3)
    family_history: int = Field(..., ge=0, le=3)
    melanin_incontinence: int = Field(..., ge=0, le=3)
    eosinophils_infiltrate: int = Field(..., ge=0, le=3)
    PNL_infiltrate: int = Field(..., ge=0, le=3)
    fibrosis_papillary_dermis: int = Field(..., ge=0, le=3)
    exocytosis: int = Field(..., ge=0, le=3)
    acanthosis: int = Field(..., ge=0, le=3)
    hyperkeratosis: int = Field(..., ge=0, le=3)
    parakeratosis: int = Field(..., ge=0, le=3)
    clubbing_rete_ridges: int = Field(..., ge=0, le=3)
    elongation_rete_ridges: int = Field(..., ge=0, le=3)
    thinning_suprapapillary_epidermis: int = Field(..., ge=0, le=3)
    spongiform_pustule: int = Field(..., ge=0, le=3)
    munro_microabcess: int = Field(..., ge=0, le=3)
    focal_hypergranulosis: int = Field(..., ge=0, le=3)
    disappearance_granular_layer: int = Field(..., ge=0, le=3)
    vacuolisation_damage_basal_layer: int = Field(..., ge=0, le=3)
    spongiosis: int = Field(..., ge=0, le=3)
    saw_tooth_appearance_retes: int = Field(..., ge=0, le=3)
    follicular_horn_plug: int = Field(..., ge=0, le=3)
    perifollicular_parakeratosis: int = Field(..., ge=0, le=3)
    inflammatory_mononuclear_infiltrate: int = Field(..., ge=0, le=3)
    band_like_infiltrate: int = Field(..., ge=0, le=3)
    age: float = Field(..., gt=0, description="Edad del paciente")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Respuesta con el resultado de la predicción."""

    predicted_class: int = Field(..., description="Clase predicha (1-6)")
    pathology_name: str = Field(..., description="Nombre de la patología")
    confidence: float = Field(
        ..., ge=0, le=1, description="Confianza de la predicción"
    )
    probabilities: dict[str, float] = Field(
        ..., description="Probabilidades por clase"
    )
    model_version: str = Field(..., description="Versión del modelo")


class HealthResponse(BaseModel):
    """Respuesta del health check."""

    status: str
    model_loaded: bool
    model_version: Optional[str] = None


class StepFunctionInput(BaseModel):
    """Input para Step Functions (validación)."""

    body: dict
    request_id: Optional[str] = None


class ValidationResult(BaseModel):
    """Resultado de la validación de datos."""

    valid: bool
    errors: list[str] = Field(default_factory=list)
    validated_data: Optional[dict] = None


class SaveResultInput(BaseModel):
    """Input para guardar resultado en DynamoDB."""

    prediction: dict
    input_data: dict
    request_id: Optional[str] = None
