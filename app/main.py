"""FastAPI app serving the digits RandomForest model fetched from MLflow/Dagshub."""
import json
import os
from typing import List

import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
N_FEATURES = 64  # 8x8 digit images, pixel values 0-16

model = mlflow.sklearn.load_model(MODEL_DIR)
with open(os.path.join(MODEL_DIR, "model_info.json")) as f:
    model_info = json.load(f)

app = FastAPI(title="Digits classifier")


class PredictRequest(BaseModel):
    instances: List[List[float]] = Field(
        ..., min_length=1, description="One or more rows of 64 pixel values (0-16)"
    )


class PredictResponse(BaseModel):
    predictions: List[int]
    model_name: str
    model_version: str


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    bad = [i for i, row in enumerate(request.instances) if len(row) != N_FEATURES]
    if bad:
        raise HTTPException(
            status_code=422,
            detail=f"Each instance needs {N_FEATURES} features; bad rows: {bad}",
        )
    preds = model.predict(np.asarray(request.instances, dtype=float))
    return PredictResponse(
        predictions=[int(p) for p in preds],
        model_name=model_info["name"],
        model_version=str(model_info["version"]),
    )
