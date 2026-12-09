from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_engine import MLEngine
from ai_engine.datasets import DatasetLoader, DatasetValidationError


def test_dataset_loader_accepts_missing_features_and_rejects_infinity(
    tmp_path: Path,
) -> None:
    loader = DatasetLoader(tmp_path / "datasets")
    records = [
        {"value": float(index) if index else None, "label": "yes" if index % 2 else "no"}
        for index in range(8)
    ]

    dataset = loader.load("label", records=records)
    assert np.isnan(dataset.features.loc[0, "value"])

    records[0]["value"] = float("inf")
    with pytest.raises(DatasetValidationError, match="infinite values"):
        loader.load("label", records=records)


def test_engine_persists_and_loads_a_versioned_model(tmp_path: Path) -> None:
    engine = MLEngine(tmp_path / "datasets", tmp_path / "models")
    records = [
        {
            "signal": index % 2,
            "label": "yes" if index % 2 else "no",
        }
        for index in range(20)
    ]

    metadata = engine.train(
        name="persisted",
        target="label",
        records=records,
        n_estimators=8,
    )
    loaded = engine.get_model("persisted", version=1)
    result = engine.predict(
        "persisted", [{"signal": 1}], version=1
    )

    assert metadata["id"] == loaded["id"] == "persisted:v1"
    assert result["model_id"] == "persisted:v1"
    assert result["predictions"] == ["yes"]
