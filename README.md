# Digits classifier – MLflow + Dagshub + FastAPI + Docker

A RandomForest model trained on scikit-learn's `load_digits` dataset (8×8 images → digit 0–9).
Training runs are tracked with **MLflow on Dagshub**, and every run registers a new version of the model
`digits-classifier` in the MLflow Model Registry.

A **GitHub Actions** workflow builds a **Docker** image. During `docker build`, the **latest registered model
version** is downloaded from Dagshub through MLflow and packaged with a FastAPI app that has a single
endpoint, `POST /predict`.

```
train.py / MLFlowSetup.ipynb ──► Dagshub MLflow (runs + model registry)
                                          │  latest version of "digits-classifier"
GitHub Actions ─► docker build ─► scripts/fetch_model.py ─► image: FastAPI /predict
```

## Project layout

| Path | Purpose |
|------|---------|
| `MLFlowSetup.ipynb` | The course notebook (fixed), logs and registers models on Dagshub |
| `train.py` | Same training as a script |
| `scripts/fetch_model.py` | Downloads the latest registered model (runs inside `docker build`) |
| `app/main.py` | FastAPI app with a single `/predict` endpoint |
| `Dockerfile` | Builds the serving image |
| `.github/workflows/docker-build.yml` | CI: builds the image, smoke-tests `/predict`, pushes to GHCR |

## 1. Train and register a model

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt

export MLFLOW_TRACKING_URI=https://dagshub.com/<owner>/<repo>.mlflow
export MLFLOW_TRACKING_USERNAME=<dagshub-username>
export MLFLOW_TRACKING_PASSWORD=<dagshub-access-token>
python train.py        # or run MLFlowSetup.ipynb
```

## 2. GitHub configuration

In the GitHub repo, open **Settings → Secrets and variables → Actions**:

| Kind | Name | Value |
|------|------|-------|
| Secret | `DAGSHUB_TOKEN` | Dagshub access token (Dagshub → User settings → Tokens) |
| Variable | `DAGSHUB_USERNAME` | Your Dagshub username |
| Variable | `DAGSHUB_REPO_OWNER` | Owner of the Dagshub repo |
| Variable | `DAGSHUB_REPO_NAME` | Name of the Dagshub repo |

The workflow runs on every push to `main`. After training a new model, you can also start it manually
(**Actions → Build & publish model API image → Run workflow**) so the image picks up the new version.

## 3. Build and run locally

```bash
printf '%s' "<dagshub-access-token>" > /tmp/dagshub_token
docker build -t digits-api \
  --build-arg MLFLOW_TRACKING_URI=https://dagshub.com/<owner>/<repo>.mlflow \
  --build-arg MLFLOW_TRACKING_USERNAME=<dagshub-username> \
  --build-arg MODEL_CACHE_BUST=$(date +%s) \
  --secret id=dagshub_token,src=/tmp/dagshub_token .
docker run -p 8000:8000 digits-api
```

The token is passed as a BuildKit secret, so it is never stored in the image layers.

## 4. Call the API

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "instances": [[0,0,5,13,9,1,0,0,0,0,13,15,10,15,5,0,0,3,15,2,0,11,8,0,0,4,12,0,0,8,8,0,0,5,8,0,0,9,8,0,0,4,11,0,1,12,7,0,0,2,14,5,10,12,0,0,0,0,6,13,10,0,0,0]]
}'
# {"predictions":[0],"model_name":"digits-classifier","model_version":"2"}
```

Each instance must contain 64 pixel values (0–16). Interactive docs are available at `http://localhost:8000/docs`.
