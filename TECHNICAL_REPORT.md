# NeuralForge AI Technical Report

## Summary

Extended the existing FastAPI service with a local machine-learning engine and
built a React engineering workspace connected to its real API. The training
engine now supports advanced classical, anomaly-detection, and PyTorch models,
asynchronous progress reporting, local experiment tracking, tuning, and model
explanations. The original home response remains unchanged. The health endpoint
retains its response shape and now reports that the integrated engine is ready.

## Architecture

- `ai_engine/datasets.py` loads inline records or CSV files from the local
  `datasets/` directory, checks labels/features, and rejects invalid or
  out-of-directory file paths.
- `ai_engine/trainer.py` handles preprocessing, train/test splitting,
  Random Forest and PyTorch classification, and holdout metrics.
- `ai_engine/advanced_models.py` defines the PyTorch MLP, LSTM, and autoencoder.
- `ai_engine/advanced_training.py` dispatches model training, validation,
  evaluation, tuning, checkpoints, prediction, and SHAP explanations.
- `ai_engine/training_jobs.py` manages asynchronous training status and
  progress for the Training Studio.
- `ai_engine/model_store.py` saves artifacts and metadata under
  `models/<model-name>/v<version>/`, assigning an incrementing version.
- `ai_engine/service.py` exposes the engine operations used by the API.
- `backend/main.py` defines the FastAPI request schemas, routes, error mapping,
  and logging.
- `ai_engine/security_training/` contains the separate security dataset
  generator, preprocessing, evaluation, and runnable trainer. It saves the
  Random Forest, scaler, and JSON metrics under `models/security/`.

Numeric missing values are imputed with the median; categorical missing values
are filled and categorical features are one-hot encoded. CSV files are limited
to 25 MB and must resolve inside `datasets/`. Training requires at least five
rows and two target classes.

Reported metrics are accuracy, loss, weighted precision, weighted recall, and
weighted F1 on a held-out test split. Training uses the remaining data; neural
models use an additional validation split for early stopping. Optuna selects
parameters using a validation split from the training data, keeping the test
split for final evaluation. The neural network uses Adam and supports
configurable epochs, learning rate, batch size, hidden units, and
`cross_entropy` or binary-only `bce_with_logits` loss.

Supported training algorithms are Random Forest, XGBoost, Isolation Forest,
PyTorch MLP, LSTM, and Autoencoder; `neural_network` remains an alias for the
existing MLP model. PyTorch models support CPU or CUDA selection (`auto`
resolves to an available device), early stopping, and best-state checkpoints.
Optuna tuning is opt-in and searches algorithm-specific parameters. MLflow run
metadata and artifacts, Optuna studies, and checkpoints are stored locally;
SHAP KernelExplainer explanations are capped at 10 rows and 100 transformed
features.
Anomaly algorithms require selecting a target class as the anomaly class.

## Frontend

The `frontend/` application uses React, TypeScript, and Vite, with Lucide React
icons, Recharts for evaluation charts, and Framer Motion for transitions.
Features are separated into page components and a typed API client. It includes
the overview, dataset manager, model studio, training studio, prediction
playground, model registry, training history, neural-network visualization,
system health, and settings views.

The UI reads health, model versions, version metadata, and prediction results
from the FastAPI API. Dataset CSV files are parsed locally and submitted as
inline records. The development server proxies `/api` to the local backend;
the API base URL can also be configured in Settings. Metric charts use saved
evaluation metrics from the API; no per-epoch training data is fabricated.
Empty registries and unavailable services have explicit empty/error states.
The Training Studio selects the algorithm, device, model-specific parameters,
and optional tuning; it polls the real training-job API for status, progress,
metrics, errors, and checkpoint availability.

## HTTP API

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | Existing service status |
| `GET` | `/api/health` | Backend/engine health |
| `POST` | `/api/datasets/validate` | Validate inline records or a local CSV |
| `POST` | `/api/train` | Train and save a versioned classifier |
| `POST` | `/api/training-jobs` | Start asynchronous model training |
| `GET` | `/api/training-jobs/{job_id}` | Read training status and progress |
| `POST` | `/api/predict` | Predict with a selected or latest model version |
| `GET` | `/api/models` | List each model's latest version |
| `GET` | `/api/models/{model_name}/versions` | List model versions |
| `GET` | `/api/models/{model_name}/versions/{version}` | Read version metadata |
| `POST` | `/api/models/{model_name}/explain` | Explain predictions with local SHAP |

Requests are validated with Pydantic. Invalid input returns HTTP 422, missing
datasets/models return HTTP 404, and unexpected engine errors are logged and
returned as HTTP 500 without exposing internal exception details.

## Dependencies and Verification

Added `pytest` and Starlette's supported `httpx2` test client to
`requirements.txt`. Existing FastAPI, Pandas, NumPy, scikit-learn, and PyTorch
dependencies were already declared and installed in the project environment.
The frontend dependencies, including its UI, charting, animation, and test
libraries, are managed by `frontend/package.json` and its lockfile. No paid API
or remote inference service is used. XGBoost, Optuna, MLflow, and SHAP are
declared in `requirements.txt`; the security-training command uses the existing
NumPy, Pandas, scikit-learn, and joblib dependencies.

Validation completed in the NeuralForgeAI virtual environment and frontend:

- `python -m pytest -q` — **22 passed**, including all six algorithms, model
  persistence/prediction, job progress, incremental Random Forest progress,
  batch-size validation, Optuna validation isolation, and SHAP tests.
- `python -m compileall -q ai_engine backend tests` — **passed**
- `python -m pip check` — **no broken requirements**
- `python -m ai_engine.security_training.trainer` — **passed**; model, scaler,
  and metrics were saved under `models/security/`
- Security trainer evaluation on its generated synthetic dataset:
  accuracy **1.0**, precision **1.0**, recall **1.0**, F1 **1.0**; confusion
  matrix `[[1609, 0], [0, 391]]`. These synthetic-data results do not establish
  real-world model performance.
- `npm run build` — **passed**, including TypeScript compilation
- `npm run lint` — **passed**
- `npm test` — **3 passed**
- Live Vite proxy checks: `GET /api/health`, `GET /api/models`, and
  `POST /api/datasets/validate` — **passed** with a six-row inline dataset
- Browser check at a 390px CSS viewport — **passed**; navigation and dashboard
  render with no horizontal page overflow

The frontend live API smoke check deliberately did not train or save a model;
security-training artifacts were created separately by the command above.

CUDA execution could not be exercised in the CPU-only environment; explicit
CUDA requests are validated against runtime availability.
