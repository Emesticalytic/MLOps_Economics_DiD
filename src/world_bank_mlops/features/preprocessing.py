"""Preprocessing, outlier handling, and dataset splitting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from world_bank_mlops.config.settings import Settings


@dataclass(frozen=True)
class DatasetSplit:
    """Container for time-aware dataset splits."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip extreme numeric values using the IQR rule."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor
        self.lower_bounds_: Optional[np.ndarray] = None
        self.upper_bounds_: Optional[np.ndarray] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: object = None) -> "IQRClipper":
        array = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(array, 25, axis=0)
        q3 = np.nanpercentile(array, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if self.lower_bounds_ is None or self.upper_bounds_ is None:
            raise RuntimeError("IQRClipper must be fitted before transform is called.")

        array = np.asarray(X, dtype=float)
        return np.clip(array, self.lower_bounds_, self.upper_bounds_)


def split_dataset(df: pd.DataFrame, settings: Settings) -> DatasetSplit:
    """Split the panel by year to respect temporal ordering."""

    train = df[df["year"] <= settings.train_end_year].copy()
    validation = df[
        (df["year"] > settings.train_end_year) & (df["year"] <= settings.validation_end_year)
    ].copy()
    test = df[df["year"] >= settings.test_start_year].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("One of the train, validation, or test splits is empty.")

    return DatasetSplit(train=train, validation=validation, test=test)


def build_preprocessor(settings: Settings) -> ColumnTransformer:
    """Construct the feature preprocessing graph."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("outlier_clipper", IQRClipper()),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, settings.numeric_features),
            ("categorical", categorical_pipeline, settings.categorical_features),
        ]
    )


def build_outlier_report(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Summarize how many rows look like IQR outliers before clipping."""

    report: dict[str, dict[str, float]] = {}
    for column in columns:
        series = df[column].dropna()
        if series.empty:
            report[column] = {"count": 0.0, "ratio": 0.0}
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        report[column] = {
            "count": float(outlier_count),
            "ratio": float(outlier_count / max(len(series), 1)),
        }
    return report


def split_features_target(
    df: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features from the target column."""

    X = df[settings.feature_columns].copy()
    y = df[settings.target_column].copy()
    return X, y
