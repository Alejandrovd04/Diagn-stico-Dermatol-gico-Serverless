# Proyecto de Diagnóstico Dermatológico Serverless

Bienvenido al repositorio de mi proyecto de diagnóstico dermatológico. El objetivo de este proyecto ha sido llevar un modelo de machine learning (desarrollado inicialmente en `scikit-learn` en un entorno local) a un entorno de producción en la nube. Para ello, se ha diseñado una arquitectura Serverless en AWS, buscando escalabilidad y eficiencia en costes.

## 📌 Descripción

El sistema consiste en una API que recibe una serie de parámetros clínicos y dermatológicos y devuelve una predicción diagnóstica utilizando un modelo previamente entrenado.

Para lograr una arquitectura escalable, la aplicación está desarrollada con **FastAPI** y se ejecuta dentro de una función **AWS Lambda** (usando la librería Mangum para adaptar peticiones HTTP). Toda la infraestructura en la nube está gestionada y automatizada a través de Infraestructura como Código (IaC) con **AWS CDK**, asegurando así que el despliegue sea replicable y ordenado.

## 🛠️ Stack Tecnológico

*   **Machine Learning**: `scikit-learn`, `pandas`, `numpy` (utilizados para el preprocesamiento de datos y el entrenamiento del modelo).
*   **Backend / API**: `FastAPI`, `pydantic` (para validación estricta de los datos de entrada) y `mangum`.
*   **Infraestructura en la Nube (AWS)**: `AWS Lambda`, `API Gateway` y `AWS CDK` (escrito en Python).
*   **Contenedores**: `Docker` (utilizado para empaquetar la función Lambda junto con las dependencias de Machine Learning y superar las limitaciones de tamaño estándar de AWS).

## 📂 Estructura del Proyecto

El repositorio está organizado de la siguiente manera:

```text
serveless/
├── app/                        # Reglas de negocio y API (main.py, schemas, routes, etc.)
├── cdk/                        # Definición de la infraestructura usando AWS CDK
├── lambdas/                    # Código y configuraciones específicas para funciones Lambda
├── model/                      # Artefactos del modelo entrenado (joblib) y preprocesadores
├── tests/                      # Pruebas unitarias y de integración
├── Diagnostico_dermatologico.ipynb  # Notebook original: limpieza de datos y entrenamiento
├── Dockerfile                  # Receta para construir la imagen de Docker de la Lambda
├── dermatology_database_1.csv  # Dataset crudo original (solo para referencia/entrenamiento)
└── requirements.txt            # Dependencias del proyecto de Python
```

## 🚀 Despliegue y Ejecución

Para replicar este proyecto, es necesario tener instalados **Python 3.10+**, **Docker** y **Node.js** (requerido por el CLI de AWS CDK). También es fundamental tener configuradas las credenciales de AWS (`aws configure`).

### 1. Ejecución en Local (Desarrollo)

1. Crear un entorno virtual: `python -m venv venv` y activarlo.
2. Instalar las dependencias: `pip install -r requirements.txt`.
3. Iniciar el servidor local de desarrollo: `uvicorn app.main:app --reload`.
4. Acceder a `http://localhost:8000/docs` para visualizar la documentación autogenerada (Swagger) y probar los endpoints.

### 2. Despliegue en AWS (Producción)

1. Navegar al directorio de CDK: `cd cdk`.
2. Si es la primera vez que se utiliza CDK en la cuenta/región de AWS, inicializar el entorno: `cdk bootstrap`.
3. Ejecutar el despliegue (se construirá la imagen Docker localmente y se subirá a AWS ECR): `cdk deploy`.
4. Finalizado el proceso, la consola mostrará la URL pública del API Gateway listo para recibir peticiones.

## 📝 Trabajo Futuro (TODOs)

- [x] Entrenamiento y validación del modelo base con scikit-learn.
- [x] Creación de la API de predicción con FastAPI.
- [x] Containerización de la API.
- [x] Despliegue automatizado en AWS Lambda mediante AWS CDK.
- [ ] Desarrollar una interfaz de usuario (Frontend web) para facilitar el uso y realizar demostraciones.
- [ ] Implementar almacenamiento persistente en bases de datos (Amazon DynamoDB) para registrar predicciones y evaluar el rendimiento continuo.
- [ ] Ampliar la cobertura de testing.
