"""
Lambda de Validación de Datos.

Valida que los datos de entrada contengan las 34 variables clínicas
con valores en los rangos correctos antes de proceder con la predicción.
"""

import json


# Las 34 features clínicas del dataset
CLINICAL_FEATURES = [
    "erythema", "scaling", "definite_borders", "itching",
    "koebner_phenomenon", "polygonal_papules", "follicular_papules",
    "oral_mucosal_involvement", "knee_and_elbow_involvement",
    "scalp_involvement", "family_history", "melanin_incontinence",
    "eosinophils_infiltrate", "PNL_infiltrate", "fibrosis_papillary_dermis",
    "exocytosis", "acanthosis", "hyperkeratosis", "parakeratosis",
    "clubbing_rete_ridges", "elongation_rete_ridges",
    "thinning_suprapapillary_epidermis", "spongiform_pustule",
    "munro_microabcess", "focal_hypergranulosis",
    "disappearance_granular_layer", "vacuolisation_damage_basal_layer",
    "spongiosis", "saw_tooth_appearance_retes", "follicular_horn_plug",
    "perifollicular_parakeratosis", "inflammatory_mononuclear_infiltrate",
    "band_like_infiltrate", "age",
]

# Features que toman valores 0-3
ORDINAL_FEATURES = [f for f in CLINICAL_FEATURES if f != "age"]


def handler(event, context):
    """
    Valida los datos de entrada para la predicción.

    Input (event):
        {
            "body": { ... 34 features ... },
            "request_id": "optional-id"
        }

    Output:
        {
            "valid": true/false,
            "errors": [...],
            "validated_data": { ... } o null,
            "request_id": "..."
        }
    """
    errors = []
    body = event.get("body", {})
    request_id = event.get("request_id", "unknown")

    # Si body es string (viene de API Gateway), parsearlo
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return {
                "valid": False,
                "errors": ["El cuerpo del request no es JSON válido"],
                "validated_data": None,
                "request_id": request_id,
            }

    # Verificar que todas las features estén presentes
    missing = [f for f in CLINICAL_FEATURES if f not in body]
    if missing:
        errors.append(f"Campos faltantes: {', '.join(missing)}")

    # Validar valores de features ordinales (0-3)
    for feature in ORDINAL_FEATURES:
        if feature in body:
            value = body[feature]
            if not isinstance(value, (int, float)):
                errors.append(f"'{feature}' debe ser numérico, recibido: {type(value).__name__}")
            elif int(value) < 0 or int(value) > 3:
                errors.append(f"'{feature}' debe estar entre 0 y 3, recibido: {value}")

    # Validar edad
    if "age" in body:
        age = body["age"]
        if not isinstance(age, (int, float)):
            errors.append(f"'age' debe ser numérico, recibido: {type(age).__name__}")
        elif age <= 0:
            errors.append(f"'age' debe ser mayor que 0, recibido: {age}")

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "validated_data": None,
            "request_id": request_id,
        }

    # Construir datos validados (solo las features necesarias)
    validated_data = {f: body[f] for f in CLINICAL_FEATURES}

    return {
        "valid": True,
        "errors": [],
        "validated_data": validated_data,
        "request_id": request_id,
    }
