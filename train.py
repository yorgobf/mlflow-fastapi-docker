"""Train RandomForest models on the digits dataset, log them to MLflow on Dagshub
and register them in the MLflow Model Registry (same steps as MLFlowSetup.ipynb).

Auth (pick one):
  * Set MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD
    (password = your Dagshub access token), or
  * Set DAGSHUB_REPO_OWNER / DAGSHUB_REPO_NAME and log in interactively via dagshub.init().
"""
import os

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "RandomForest_V1.0.1")
MODEL_NAME = os.getenv("MODEL_NAME", "digits-classifier")


def configure_tracking() -> None:
    if os.getenv("MLFLOW_TRACKING_URI"):
        return  # mlflow reads the URI + username/password env vars itself
    import dagshub

    dagshub.init(
        repo_owner=os.environ["DAGSHUB_REPO_OWNER"],
        repo_name=os.environ["DAGSHUB_REPO_NAME"],
        mlflow=True,
    )


def train_and_log_model(n_estimators, max_depth, run_name, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=run_name):
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(X_test, predictions),
            registered_model_name=MODEL_NAME,  # creates a new registry version each run
        )
        print(
            f"Logged {run_name}: n_estimators={n_estimators}, "
            f"max_depth={max_depth}, accuracy={accuracy:.4f}"
        )


def main() -> None:
    configure_tracking()
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = load_digits()
    splits = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

    train_and_log_model(20, 5, "random_forest_model_run_1", *splits)
    # Trained last -> becomes the latest registered version served by the API
    train_and_log_model(100, 10, "random_forest_model_run_V1.0.2", *splits)


if __name__ == "__main__":
    main()
