from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target

from .base import MLConfig, MLError
from .pipeline import build_pipeline
from .evaluation import evaluate_model


def validate_training_data(
    df: pd.DataFrame,
    config: MLConfig
) -> None:

    if not isinstance(df, pd.DataFrame):
        raise MLError(
            "Expected a pandas DataFrame"
        )

    if df.empty:
        raise MLError(
            "Dataset is empty"
        )

    if not df.columns.is_unique:
        raise MLError(
            "Duplicate column names are not allowed"
        )

    if not all(
        isinstance(col, str)
        for col in df.columns
    ):
        raise MLError(
            "Column names must be strings"
        )

    if config.target not in df.columns:
        raise MLError(
            f"Target column not found: "
            f"{config.target}"
        )

    if df.shape[1] < 2:
        raise MLError(
            "At least one feature column is required"
        )

    if len(df) < 10:
        raise MLError(
            "At least 10 rows are required"
        )

    y = df[config.target]

    if y.isna().any():
        raise MLError(
            "Target column contains missing values"
        )

    numeric_df = df.select_dtypes(
        include="number"
    )

    if np.isinf(
        numeric_df.to_numpy(
            dtype=float,
            na_value=np.nan
        )
    ).any():
        raise MLError(
            "Dataset contains infinite values"
        )

    if config.task == "regression":

        if not pd.api.types.is_numeric_dtype(y):
            raise MLError(
                "Regression requires a numeric target"
            )

    elif config.task == "classification":

        if type_of_target(y) not in {
            "binary",
            "multiclass"
        }:
            raise MLError(
                "Invalid classification target"
            )

        if y.nunique() < 2:
            raise MLError(
                "Classification requires at least "
                "two target classes"
            )

        if y.value_counts().min() < 2:
            raise MLError(
                "Each target class must contain "
                "at least two observations"
            )


def split_dataset(
    df: pd.DataFrame,
    config: MLConfig
) -> tuple:

    X = df.drop(
        columns=[config.target]
    )

    y = df[config.target]

    stratify = (
        y
        if config.task == "classification"
        else None
    )

    try:

        return train_test_split(
            X,
            y,
            test_size=config.test_size,
            random_state=config.random_state,
            stratify=stratify
        )

    except ValueError as error:

        raise MLError(
            f"Dataset splitting failed: {error}"
        ) from error


def train_model(
    df: pd.DataFrame,
    config: MLConfig
) -> dict:

    total_start = perf_counter()

    validate_training_data(
        df,
        config
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = split_dataset(
        df,
        config
    )

    pipeline = build_pipeline(
        X_train,
        config
    )

    try:

        training_start = perf_counter()

        pipeline.fit(
            X_train,
            y_train
        )

        training_time = (
            perf_counter() - training_start
        )

        prediction_start = perf_counter()

        predictions = pipeline.predict(
            X_test
        )

        prediction_time = (
            perf_counter() - prediction_start
        )

        metrics = evaluate_model(
            y_test,
            predictions,
            config.task
        )

    except Exception as error:

        raise MLError(
            f"Model training or evaluation "
            f"failed: {error}"
        ) from error

    return {
        "pipeline": pipeline,

        "config": config.model_dump(),

        "feature_schema": {
            "columns": X_train.columns.tolist(),

            "data_types": (
                X_train.dtypes
                .astype(str)
                .to_dict()
            )
        },

        "dataset": {
            "total_rows": len(df),
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "feature_count": X_train.shape[1]
        },

        "metrics": metrics,

        "timing": {
            "training_seconds": round(
                training_time,
                6
            ),

            "prediction_seconds": round(
                prediction_time,
                6
            ),

            "total_seconds": round(
                perf_counter() - total_start,
                6
            )
        }
    }