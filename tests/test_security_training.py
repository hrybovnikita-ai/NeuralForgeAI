import json
from pathlib import Path

import joblib

from ai_engine.security_training import trainer
from ai_engine.security_training.dataset import generate_dataset


def test_security_training_saves_model_scaler_and_metrics(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(trainer, "MODEL_DIR", tmp_path / "security")
    monkeypatch.setattr(
        trainer,
        "generate_dataset",
        lambda samples: generate_dataset(samples=min(samples, 300)),
    )

    metrics = trainer.train_security_model(samples=300)

    model_path = tmp_path / "security" / "random_forest.pkl"
    scaler_path = tmp_path / "security" / "scaler.pkl"
    metrics_path = tmp_path / "security" / "metrics.json"

    assert model_path.is_file()
    assert scaler_path.is_file()
    assert metrics_path.is_file()
    assert joblib.load(model_path).n_features_in_ == 6
    assert joblib.load(scaler_path).n_features_in_ == 6

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "confusion_matrix",
    }
    assert sum(map(sum, metrics["confusion_matrix"])) == 60
