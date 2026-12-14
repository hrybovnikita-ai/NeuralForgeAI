from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Callable, Literal
from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine import MLEngine
from ai_engine.datasets import DatasetValidationError
from ai_engine.training_jobs import TrainingJobManager
from ai_engine.provider_gateway import ProviderGateway

from backend.ai_api import router as ai_router
from backend.inference_api import InferenceAPI, router as inference_router
from backend.llm_training_api import router as llm_training_router
from backend.vision_api import router as vision_router
from backend.evaluation_api import router as evaluation_router

from backend.rag_evaluation_api import (
    router as rag_evaluation_router,
)

from backend.training_recovery_api import (
    router as training_recovery_router,
)

from backend.training_monitor_api import (
    router as training_monitor_router,
)


logger = logging.getLogger("neuralforge")
logging.basicConfig(level=logging.INFO)


# ==========================================
# REQUEST MODELS
# ==========================================


class DatasetRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target: str = Field(
        min_length=1,
        max_length=128,
    )

    records: list[dict[str, Any]] | None = None

    dataset_path: str | None = Field(
        default=None,
        max_length=256,
    )

    @model_validator(mode="after")
    def require_one_source(self) -> DatasetRequest:

        if (self.records is None) == (self.dataset_path is None):

            raise ValueError(
                "Provide exactly one of records or dataset_path."
            )

        return self


class TrainRequest(DatasetRequest):

    model_name: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$"
    )

    algorithm: Literal[
        "random_forest",
        "isolation_forest",
        "xgboost",
        "neural_network",
        "pytorch_mlp",
        "lstm",
        "autoencoder",
    ] = "random_forest"

    test_size: float = Field(
        default=0.2,
        gt=0.0,
        lt=0.5,
        allow_inf_nan=False,
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=2_147_483_647,
    )

    n_estimators: int = Field(
        default=100,
        ge=1,
        le=1000,
    )

    max_depth: int | None = Field(
        default=None,
        ge=1,
        le=100,
    )

    epochs: int = Field(
        default=100,
        ge=1,
        le=1000,
    )

    batch_size: int = Field(
        default=64,
        ge=1,
        le=2048,
    )

    learning_rate: float = Field(
        default=0.001,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    hidden_units: int = Field(
        default=64,
        ge=1,
        le=512,
    )

    loss_function: Literal[
        "cross_entropy",
        "bce_with_logits",
    ] = "cross_entropy"

    device: Literal[
        "auto",
        "cpu",
        "cuda",
    ] = "auto"

    early_stopping_patience: int = Field(
        default=10,
        ge=0,
        le=100,
    )

    sequence_length: int = Field(
        default=8,
        ge=2,
        le=256,
    )

    contamination: float = Field(
        default=0.05,
        gt=0.0,
        lt=0.5,
        allow_inf_nan=False,
    )

    anomaly_class: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )

    tune: bool = False

    tuning_trials: int = Field(
        default=10,
        ge=1,
        le=50,
    )


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$"
    )

    version: int | None = Field(
        default=None,
        ge=1,
    )

    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=10_000,
    )


class ExplainRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version: int | None = Field(
        default=None,
        ge=1,
    )

    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=100,
    )


# ==========================================
# APPLICATION FACTORY
# ==========================================


def create_app(
    engine: MLEngine | None = None,
    provider_gateway: ProviderGateway | None = None,
) -> FastAPI:

    application = FastAPI(
        title="NeuralForge AI",
        description="AI Engineering Platform",
        version="1.0.0",
    )

    # ======================================
    # APPLICATION STATE
    # ======================================

    application.state.ai_engine = engine or MLEngine(
        datasets_dir=PROJECT_ROOT / "datasets",
        models_dir=PROJECT_ROOT / "models",
    )

    application.state.training_jobs = TrainingJobManager()

    application.state.provider_gateway = (
        provider_gateway or ProviderGateway()
    )

    # Lazy initialization via /api/ai/rag*
    application.state.rag_service = None
    application.state.inference = InferenceAPI()

    # ======================================
    # API ROUTERS
    # ======================================

    application.include_router(ai_router)
    application.include_router(inference_router)

    application.include_router(llm_training_router)

    application.include_router(vision_router)

    application.include_router(evaluation_router)

    application.include_router(rag_evaluation_router)

    application.include_router(training_recovery_router)

    application.include_router(training_monitor_router)

    # ======================================
    # SYSTEM ENDPOINTS
    # ======================================

    @application.get("/")
    def home() -> dict[str, str]:

        return {
            "project": "NeuralForge AI",
            "status": "online",
            "version": "1.0.0",
        }

    @application.get("/api/health")
    def health() -> dict[str, str]:

        return {
            "status": "healthy",
            "ai_engine": "ready",
        }

    # ======================================
    # DATASET VALIDATION
    # ======================================

    @application.post("/api/datasets/validate")
    def validate_dataset(
        payload: DatasetRequest,
        request: Request,
    ) -> dict[str, Any]:

        return _run_engine(
            "Dataset validation",
            lambda: request.app.state.ai_engine.validate_dataset(
                payload.target,
                payload.records,
                payload.dataset_path,
            ),
        )

    # ======================================
    # MODEL TRAINING
    # ======================================

    @application.post("/api/train")
    def train(
        payload: TrainRequest,
        request: Request,
    ) -> dict[str, Any]:

        options = payload.model_dump(
            exclude={
                "target",
                "records",
                "dataset_path",
            }
        )

        model_name = options.pop("model_name")

        return _run_engine(
            "Model training",
            lambda: request.app.state.ai_engine.train(
                name=model_name,
                target=payload.target,
                records=payload.records,
                dataset_path=payload.dataset_path,
                **options,
            ),
        )

    # ======================================
    # ASYNCHRONOUS TRAINING JOBS
    # ======================================

    @application.post(
        "/api/training-jobs",
        status_code=status.HTTP_202_ACCEPTED,
    )
    def start_training_job(
        payload: TrainRequest,
        request: Request,
    ) -> dict[str, Any]:

        options = payload.model_dump()

        options["name"] = options.pop("model_name")

        return request.app.state.training_jobs.submit(
            request.app.state.ai_engine,
            options,
        )

    @application.get("/api/training-jobs/{job_id}")
    def training_job(
        job_id: str,
        request: Request,
    ) -> dict[str, Any]:

        try:

            return request.app.state.training_jobs.get(
                job_id,
            )

        except KeyError as exc:

            raise HTTPException(
                status_code=404,
                detail=f"Training job '{job_id}' was not found.",
            ) from exc

    # ======================================
    # MODEL PREDICTION
    # ======================================

    @application.post("/api/predict")
    def prediction(
        payload: PredictionRequest,
        request: Request,
    ) -> dict[str, Any]:

        return _run_engine(
            "Prediction",
            lambda: request.app.state.ai_engine.predict(
                payload.model_name,
                payload.records,
                payload.version,
            ),
        )

    # ======================================
    # MODEL REGISTRY
    # ======================================

    @application.get("/api/models")
    def models(
        request: Request,
    ) -> list[dict[str, Any]]:

        return request.app.state.ai_engine.list_models()

    @application.get("/api/models/{model_name}/versions")
    def model_versions(
        model_name: str,
        request: Request,
    ) -> list[dict[str, Any]]:

        return _run_engine(
            "Model version listing",
            lambda: request.app.state.ai_engine.list_versions(
                model_name,
            ),
        )

    @application.get(
        "/api/models/{model_name}/versions/{version}"
    )
    def model_version(
        model_name: str,
        version: int,
        request: Request,
    ) -> dict[str, Any]:

        return _run_engine(
            "Model lookup",
            lambda: request.app.state.ai_engine.get_model(
                model_name,
                version,
            ),
        )

    # ======================================
    # MODEL EXPLAINABILITY
    # ======================================

    @application.post("/api/models/{model_name}/explain")
    def explain_model(
        model_name: str,
        payload: ExplainRequest,
        request: Request,
    ) -> dict[str, Any]:

        return _run_engine(
            "Model explanation",
            lambda: request.app.state.ai_engine.explain(
                model_name,
                payload.records,
                payload.version,
            ),
        )

    return application


# ==========================================
# ENGINE ERROR HANDLING
# ==========================================


def _run_engine(
    operation: str,
    action: Callable[[], Any],
) -> Any:

    try:
        return action()

    except FileNotFoundError as exc:
        logger.info(
            "%s resource not found: %s",
            operation,
            exc,
        )

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (DatasetValidationError, ValueError) as exc:
        logger.info(
            "%s rejected: %s",
            operation,
            exc,
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "%s failed",
            operation,
        )

        raise HTTPException(
            status_code=500,
            detail=f"{operation} failed; see server logs.",
        ) from exc


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
    )
