"""Download the latest trained model from the MLflow registry on Dagshub.

Runs at `docker build` time. Reads the standard MLflow env vars:
  MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD
and MODEL_NAME (default: digits-classifier).
"""
import json
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = os.getenv("MODEL_NAME", "digits-classifier")
DEST = sys.argv[1] if len(sys.argv) > 1 else "model"


def main() -> None:
    if not os.getenv("MLFLOW_TRACKING_URI"):
        sys.exit("MLFLOW_TRACKING_URI is not set")

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        sys.exit(f"No registered versions found for model '{MODEL_NAME}'")

    latest = max(versions, key=lambda v: int(v.version))
    print(f"Fetching {MODEL_NAME} v{latest.version} (run {latest.run_id})")

    os.makedirs(DEST, exist_ok=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{latest.version}", dst_path=DEST
    )
    with open(os.path.join(DEST, "model_info.json"), "w") as f:
        json.dump(
            {"name": MODEL_NAME, "version": latest.version, "run_id": latest.run_id}, f
        )
    print(f"Model saved to {DEST}/")


if __name__ == "__main__":
    main()
