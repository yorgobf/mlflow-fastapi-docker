# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# --- Fetch the latest trained model from Dagshub (MLflow Model Registry) ---
# Non-secret settings come in as build args; the Dagshub token is a BuildKit
# secret, so it is only available during this RUN and never stored in the image.
ARG MLFLOW_TRACKING_URI
ARG MLFLOW_TRACKING_USERNAME
ARG MODEL_NAME=digits-classifier
# Change this value (e.g. to the commit SHA) to force a fresh download
ARG MODEL_CACHE_BUST=0

COPY scripts/fetch_model.py scripts/fetch_model.py
RUN --mount=type=secret,id=dagshub_token,required=true \
    echo "cache-bust: ${MODEL_CACHE_BUST}" && \
    MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI}" \
    MLFLOW_TRACKING_USERNAME="${MLFLOW_TRACKING_USERNAME}" \
    MLFLOW_TRACKING_PASSWORD="$(cat /run/secrets/dagshub_token)" \
    MODEL_NAME="${MODEL_NAME}" \
    python scripts/fetch_model.py /app/model

COPY app/ app/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

ENV MODEL_DIR=/app/model
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
