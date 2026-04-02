#!/usr/bin/env python3
"""
CDK App - Diagnóstico Dermatológico Serverless.

Despliega toda la infraestructura necesaria en AWS:
- S3 Bucket para el modelo
- DynamoDB para predicciones
- Lambda (Docker) para predicción
- Lambdas auxiliares (validación, guardar resultado)
- Step Functions para orquestación
- API Gateway como punto de entrada
"""

import aws_cdk as cdk
from stacks.dermatology_stack import DermatologyStack

app = cdk.App()

DermatologyStack(
    app,
    "DermatologyServerlessStack",
    description="Diagnóstico Dermatológico Serverless - Stack completo",
)

app.synth()
