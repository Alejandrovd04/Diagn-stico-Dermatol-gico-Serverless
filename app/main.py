"""
FastAPI Application para Diagnóstico Dermatológico.

Desplegada en AWS Lambda usando Mangum como adaptador ASGI.
"""

import os
from fastapi import FastAPI, HTTPException
from mangum import Mangum

from app.predictor import get_predictor
from app.schemas import PredictionRequest, PredictionResponse, HealthResponse


# Configuración via variables de entorno
MODEL_BUCKET = os.environ.get("MODEL_BUCKET", "")
MODEL_KEY = os.environ.get("MODEL_KEY", "model.joblib")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "local")

# App FastAPI
app = FastAPI(
    title="Diagnóstico Dermatológico API",
    description="API serverless para clasificación de 6 patologías dermatológicas",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    """Carga el modelo al iniciar (cold start en Lambda)."""
    predictor = get_predictor()
    if not predictor.is_loaded:
        if MODEL_BUCKET:
            predictor.load_model_from_s3(MODEL_BUCKET, MODEL_KEY)
        else:
            # Fallback para desarrollo local
            local_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "model",
                "model.joblib",
            )
            if os.path.exists(local_path):
                predictor.load_model_from_file(local_path)
            else:
                print("⚠ No se encontró el modelo. Ejecute model/train_model.py primero.")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check del servicio."""
    predictor = get_predictor()
    return HealthResponse(
        status="healthy" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        model_version=predictor.version,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Realiza una predicción de patología dermatológica.

    Recibe las 34 variables clínicas e histopatológicas y retorna
    la clase predicha con probabilidades.
    """
    predictor = get_predictor()

    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Intente de nuevo más tarde.",
        )

    try:
        features = request.model_dump()
        result = predictor.predict(features)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error durante la predicción: {str(e)}",
        )


# Handler para AWS Lambda (Mangum adapta ASGI → Lambda event)
handler = Mangum(app, lifespan="off")
