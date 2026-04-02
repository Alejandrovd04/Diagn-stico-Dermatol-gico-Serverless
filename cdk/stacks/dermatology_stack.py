"""
CDK Stack - Diagnóstico Dermatológico Serverless.

Define toda la infraestructura AWS:
- S3 para almacenar el modelo
- DynamoDB para guardar predicciones
- Lambda (Docker) para la API de predicción
- Lambdas auxiliares para validación y guardado
- Step Functions para orquestación del flujo
- API Gateway como punto de entrada
"""

import os
from aws_cdk import (
    Stack,
    Duration,
    RemovalPolicy,
    CfnOutput,
    aws_s3 as s3,
    aws_s3_deployment as s3deploy,
    aws_dynamodb as dynamodb,
    aws_lambda as _lambda,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as sfn_tasks,
    aws_apigateway as apigw,
    aws_iam as iam,
)
from constructs import Construct


class DermatologyStack(Stack):
    """Stack completo para el Diagnóstico Dermatológico Serverless."""

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Directorio raíz del proyecto (un nivel arriba de cdk/)
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        # ============================================================
        # 1. S3 Bucket para el modelo
        # ============================================================
        model_bucket = s3.Bucket(
            self,
            "ModelBucket",
            bucket_name=None,  # nombre auto-generado
            versioned=True,
            encryption=s3.BucketEncryption.S3_MANAGED,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

        # Desplegar el modelo al bucket (si existe)
        model_path = os.path.join(project_root, "model")
        model_file = os.path.join(model_path, "model.joblib")
        if os.path.exists(model_file):
            s3deploy.BucketDeployment(
                self,
                "DeployModel",
                sources=[s3deploy.Source.asset(model_path)],
                destination_bucket=model_bucket,
                destination_key_prefix="",
            )

        # ============================================================
        # 2. DynamoDB Table para predicciones
        # ============================================================
        predictions_table = dynamodb.Table(
            self,
            "PredictionsTable",
            table_name="dermatology-predictions",
            partition_key=dynamodb.Attribute(
                name="prediction_id", type=dynamodb.AttributeType.STRING
            ),
            sort_key=dynamodb.Attribute(
                name="timestamp", type=dynamodb.AttributeType.NUMBER
            ),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # ============================================================
        # 3. Lambda de Predicción (Docker - FastAPI)
        # ============================================================
        predict_lambda = _lambda.DockerImageFunction(
            self,
            "PredictFunction",
            function_name="dermatology-predict",
            code=_lambda.DockerImageCode.from_image_asset(
                directory=project_root,
                file="Dockerfile",
            ),
            memory_size=512,
            timeout=Duration.seconds(60),
            environment={
                "MODEL_BUCKET": model_bucket.bucket_name,
                "MODEL_KEY": "model.joblib",
                "PREDICTIONS_TABLE": predictions_table.table_name,
                "ENVIRONMENT": "production",
            },
        )

        # Permisos: leer S3
        model_bucket.grant_read(predict_lambda)

        # ============================================================
        # 4. Lambda de Validación
        # ============================================================
        validate_lambda = _lambda.Function(
            self,
            "ValidateFunction",
            function_name="dermatology-validate",
            runtime=_lambda.Runtime.PYTHON_3_11,
            handler="handler.handler",
            code=_lambda.Code.from_asset(
                os.path.join(project_root, "lambdas", "validate")
            ),
            memory_size=128,
            timeout=Duration.seconds(10),
        )

        # ============================================================
        # 5. Lambda de Guardar Resultado
        # ============================================================
        save_lambda = _lambda.Function(
            self,
            "SaveResultFunction",
            function_name="dermatology-save-result",
            runtime=_lambda.Runtime.PYTHON_3_11,
            handler="handler.handler",
            code=_lambda.Code.from_asset(
                os.path.join(project_root, "lambdas", "save_result")
            ),
            memory_size=128,
            timeout=Duration.seconds(10),
            environment={
                "PREDICTIONS_TABLE": predictions_table.table_name,
            },
        )

        # Permisos: escribir en DynamoDB
        predictions_table.grant_write_data(save_lambda)

        # ============================================================
        # 6. Step Functions - Máquina de Estados
        # ============================================================

        # Paso 1: Validar datos
        validate_task = sfn_tasks.LambdaInvoke(
            self,
            "ValidarDatos",
            lambda_function=validate_lambda,
            output_path="$.Payload",
            retry_on_service_exceptions=True,
        )

        # Paso 2: Predecir (invoca la API FastAPI a través de Lambda)
        predict_task = sfn_tasks.LambdaInvoke(
            self,
            "Predecir",
            lambda_function=predict_lambda,
            payload=sfn.TaskInput.from_object({
                "httpMethod": "POST",
                "path": "/predict",
                "headers": {"Content-Type": "application/json"},
                "body": sfn.JsonPath.string_at("States.JsonToString($.validated_data)"),
            }),
            output_path="$.Payload",
            retry_on_service_exceptions=True,
        )

        # Paso 3: Guardar resultado
        save_task = sfn_tasks.LambdaInvoke(
            self,
            "GuardarResultado",
            lambda_function=save_lambda,
            payload=sfn.TaskInput.from_object({
                "prediction": sfn.JsonPath.string_at("$.body"),
                "input_data": sfn.JsonPath.string_at("$.body"),
                "request_id": sfn.JsonPath.string_at("$.requestContext.requestId"),
            }),
            output_path="$.Payload",
            retry_on_service_exceptions=True,
        )

        # Estado de error
        fail_state = sfn.Fail(
            self,
            "Fallo",
            cause="Error en el flujo de predicción",
            error="PredictionFlowError",
        )

        # Estado de éxito
        success_state = sfn.Succeed(self, "Exito")

        # Definir flujo con manejo de errores
        definition = (
            validate_task
            .add_catch(fail_state, errors=["States.ALL"])
            .next(
                sfn.Choice(self, "DatosValidos")
                .when(
                    sfn.Condition.boolean_equals("$.valid", False),
                    fail_state,
                )
                .otherwise(
                    predict_task
                    .add_catch(fail_state, errors=["States.ALL"])
                    .next(
                        save_task
                        .add_catch(fail_state, errors=["States.ALL"])
                        .next(success_state)
                    )
                )
            )
        )

        state_machine = sfn.StateMachine(
            self,
            "PredictionFlow",
            state_machine_name="dermatology-prediction-flow",
            definition_body=sfn.DefinitionBody.from_chainable(definition),
            timeout=Duration.minutes(5),
        )

        # ============================================================
        # 7. API Gateway
        # ============================================================
        api = apigw.RestApi(
            self,
            "DermatologyApi",
            rest_api_name="Dermatology Diagnosis API",
            description="API para diagnóstico dermatológico serverless",
            default_cors_preflight_options=apigw.CorsOptions(
                allow_origins=apigw.Cors.ALL_ORIGINS,
                allow_methods=apigw.Cors.ALL_METHODS,
            ),
        )

        # Rol para que API Gateway invoque Step Functions
        api_sfn_role = iam.Role(
            self,
            "ApiSfnRole",
            assumed_by=iam.ServicePrincipal("apigateway.amazonaws.com"),
        )
        state_machine.grant_start_sync_execution(api_sfn_role)

        # Integración con Step Functions (ejecución síncrona)
        sfn_integration = apigw.AwsIntegration(
            service="states",
            action="StartSyncExecution",
            integration_http_method="POST",
            options=apigw.IntegrationOptions(
                credentials_role=api_sfn_role,
                request_templates={
                    "application/json": f"""{{
                        "stateMachineArn": "{state_machine.state_machine_arn}",
                        "input": "$util.escapeJavaScript($input.body)"
                    }}"""
                },
                integration_responses=[
                    apigw.IntegrationResponse(
                        status_code="200",
                        response_templates={
                            "application/json": """
                            #set($output = $util.parseJson($input.path('$.output')))
                            $input.path('$.output')
                            """
                        },
                    ),
                    apigw.IntegrationResponse(
                        status_code="500",
                        selection_pattern="5\\d{2}",
                        response_templates={
                            "application/json": '{"error": "Error interno del servidor"}'
                        },
                    ),
                ],
            ),
        )

        # Endpoint POST /predict → Step Functions
        predict_resource = api.root.add_resource("predict")
        predict_resource.add_method(
            "POST",
            sfn_integration,
            method_responses=[
                apigw.MethodResponse(status_code="200"),
                apigw.MethodResponse(status_code="500"),
            ],
        )

        # Endpoint directo GET /health → Lambda de predicción
        health_integration = apigw.LambdaIntegration(predict_lambda)
        health_resource = api.root.add_resource("health")
        health_resource.add_method("GET", health_integration)

        # ============================================================
        # Outputs
        # ============================================================
        CfnOutput(self, "ApiUrl", value=api.url, description="URL de la API")
        CfnOutput(
            self,
            "ModelBucketName",
            value=model_bucket.bucket_name,
            description="Bucket S3 del modelo",
        )
        CfnOutput(
            self,
            "PredictionsTableName",
            value=predictions_table.table_name,
            description="Tabla DynamoDB de predicciones",
        )
        CfnOutput(
            self,
            "StateMachineArn",
            value=state_machine.state_machine_arn,
            description="ARN de la máquina de estados",
        )
