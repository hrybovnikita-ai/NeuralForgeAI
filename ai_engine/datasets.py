from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class DatasetValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    features: pd.DataFrame
    labels: np.ndarray
    feature_names: list[str]
    class_names: list[str]


class DatasetLoader:
    def __init__(self, datasets_dir: Path) -> None:
        self.datasets_dir = datasets_dir.resolve()

    def load(
        self,
        target: str,
        records: list[dict[str, Any]] | None = None,
        dataset_path: str | None = None,
    ) -> Dataset:
        if (records is None) == (dataset_path is None):
            raise DatasetValidationError(
                "Provide exactly one of records or dataset_path."
            )

        if records is not None:
            if not records:
                raise DatasetValidationError("Dataset must contain at least one row.")
            frame = pd.DataFrame.from_records(records)
        else:
            frame = self._read_csv(dataset_path or "")

        if frame.empty:
            raise DatasetValidationError("Dataset must contain at least one row.")
        if not target or target not in frame.columns:
            raise DatasetValidationError(f"Target column '{target}' was not found.")
        if frame.columns.duplicated().any():
            raise DatasetValidationError("Dataset column names must be unique.")
        if any(not isinstance(column, str) or not column.strip() for column in frame):
            raise DatasetValidationError("Dataset column names must be non-empty strings.")

        frame = frame.dropna(subset=[target]).reset_index(drop=True)
        if len(frame) < 5:
            raise DatasetValidationError(
                "Dataset must contain at least 5 rows with a target value."
            )

        labels = frame.pop(target).astype(str).to_numpy()
        feature_names = [str(column) for column in frame.columns]
        if not feature_names:
            raise DatasetValidationError("Dataset must contain at least one feature.")

        for column in frame.select_dtypes(include=[np.number]).columns:
            values = frame[column].dropna().to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise DatasetValidationError(
                    f"Feature '{column}' contains infinite values."
                )

        class_names = sorted(pd.unique(labels).tolist())
        if len(class_names) < 2:
            raise DatasetValidationError(
                "Classification requires at least two distinct target classes."
            )

        return Dataset(
            features=frame,
            labels=labels,
            feature_names=feature_names,
            class_names=class_names,
        )

    def _read_csv(self, dataset_path: str) -> pd.DataFrame:
        relative_path = Path(dataset_path)
        if relative_path.is_absolute():
            raise DatasetValidationError(
                "dataset_path must be relative to the datasets directory."
            )

        resolved_path = (self.datasets_dir / relative_path).resolve()
        try:
            resolved_path.relative_to(self.datasets_dir)
        except ValueError as exc:
            raise DatasetValidationError(
                "dataset_path must stay inside the datasets directory."
            ) from exc

        if resolved_path.suffix.lower() != ".csv":
            raise DatasetValidationError("Only CSV datasets are supported.")
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Dataset '{dataset_path}' was not found.")
        if resolved_path.stat().st_size > 25 * 1024 * 1024:
            raise DatasetValidationError("Dataset files must be 25 MB or smaller.")

        try:
            return pd.read_csv(resolved_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise DatasetValidationError(f"Could not parse CSV dataset: {exc}") from exc
