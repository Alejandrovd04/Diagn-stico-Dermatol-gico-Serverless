FROM public.ecr.aws/lambda/python:3.11

# Instalar dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código de la aplicación
COPY app/ ./app/

# Handler de Lambda (Mangum adapta FastAPI a Lambda)
CMD ["app.main.handler"]
