"""
Lambda para Guardar Resultados en DynamoDB.

Guarda la predicción junto con los datos de entrada en DynamoDB
como paso final del flujo de Step Functions.
"""

import os
import json
import uuid
import time
import boto3
from decimal import Decimal


TABLE_NAME = os.environ.get("PREDICTIONS_TABLE", "dermatology-predictions")


def convert_floats(obj):
    """Convierte floats a Decimal para DynamoDB."""
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    elif isinstance(obj, dict):
        return {k: convert_floats(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats(i) for i in obj]
    return obj


def handler(event, context):
    """
    Guarda la predicción en DynamoDB.

    Input (event):
        {
            "prediction": {
                "predicted_class": 2,
                "pathology_name": "Dermatitis Seborreica",
                "confidence": 0.95,
                "probabilities": {...},
                "model_version": "1.0.0"
            },
            "input_data": { ... 34 features ... },
            "request_id": "optional-id"
        }

    Output:
        {
            "saved": true/false,
            "prediction_id": "uuid",
            "timestamp": 1234567890,
            "prediction": { ... }
        }
    """
    try:
        dynamodb = boto3.resource("dynamodb")
        table = dynamodb.Table(TABLE_NAME)

        prediction = event.get("prediction", {})
        input_data = event.get("input_data", {})
        request_id = event.get("request_id", str(uuid.uuid4()))

        prediction_id = str(uuid.uuid4())
        timestamp = int(time.time())

        # Item para DynamoDB
        item = convert_floats({
            "prediction_id": prediction_id,
            "timestamp": timestamp,
            "request_id": request_id,
            "predicted_class": prediction.get("predicted_class"),
            "pathology_name": prediction.get("pathology_name", ""),
            "confidence": prediction.get("confidence", 0),
            "probabilities": prediction.get("probabilities", {}),
            "model_version": prediction.get("model_version", ""),
            "input_data": input_data,
        })

        table.put_item(Item=item)

        return {
            "saved": True,
            "prediction_id": prediction_id,
            "timestamp": timestamp,
            "prediction": prediction,
        }

    except Exception as e:
        print(f"Error guardando en DynamoDB: {str(e)}")
        return {
            "saved": False,
            "error": str(e),
            "prediction": event.get("prediction", {}),
        }
