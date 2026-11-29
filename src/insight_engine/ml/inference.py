from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline

from .base import MLError


def get_dtype_family(dtype) -> str:

    if pd.api.types.is_bool_dtype(dtype):
        return "categorical"

    if pd.api.types.is_complex_dtype(dtype):
        return "unsupported"

    if pd.api.types.is_numeric_dtype(dtype):
        return "numeric"

    if (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        return "categorical"

    return "unsupported"


def validate_inference_data(
    df: pd.DataFrame,
    feature_schema: dict,
    allow_extra_columns: bool = False
) -> None:

    if not isinstance(df, pd.DataFrame):
        raise MLError(
            "Expected a pandas DataFrame"
        )

    if df.empty:
        raise MLError(
            "Inference dataset is empty"
        )

    if not df.columns.is_unique:
        raise MLError(
            "Duplicate column names are not allowed"
        )

    expected_columns = feature_schema["columns"]
    expected_dtypes = feature_schema["data_types"]

    missing_columns = [
        column
        for column in expected_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise MLError(
            f"Missing required features: "
            f"{missing_columns}"
        )

    extra_columns = [
        column
        for column in df.columns
        if column not in expected_columns
    ]

    if extra_columns and not allow_extra_columns:
        raise MLError(
            f"Unexpected columns: {extra_columns}"
        )

    mismatches = {}

    for column in expected_columns:

        expected_dtype = expected_dtypes[column]
        actual_dtype = df[column].dtype

        expected_family = get_dtype_family(
            pd.api.types.pandas_dtype(
                expected_dtype
            )
        )

        actual_family = get_dtype_family(
            actual_dtype
        )

        if (
            expected_family != actual_family
            or actual_family == "unsupported"
        ):

            mismatches[column] = {
                "expected": expected_dtype,
                "actual": str(actual_dtype)
            }

    if mismatches:
        raise MLError(
            f"Incompatible feature types: "
            f"{mismatches}"
        )

    numeric_df = df[expected_columns].select_dtypes(
        include="number"
    )

    if np.isinf(
        numeric_df.to_numpy(
            dtype=float,
            na_value=np.nan
        )
    ).any():

        raise MLError(
            "Inference dataset contains "
            "infinite values"
        )


def prepare_inference_data(
    df: pd.DataFrame,
    feature_schema: dict,
    allow_extra_columns: bool = False
) -> pd.DataFrame:

    validate_inference_data(
        df,
        feature_schema,
        allow_extra_columns
    )

    expected_columns = feature_schema["columns"]

    return df.loc[
        :,
        expected_columns
    ].copy()


def predict(
    saved_model: dict,
    df: pd.DataFrame,
    allow_extra_columns: bool = False
) -> dict:

    start = perf_counter()

    if not isinstance(saved_model, dict):
        raise MLError(
            "Expected a saved model dictionary"
        )

    if not {"pipeline", "metadata"}.issubset(
        saved_model
    ):
        raise MLError(
            "Invalid saved model structure"
        )

    pipeline = saved_model["pipeline"]
    metadata = saved_model["metadata"]

    if not isinstance(pipeline, Pipeline):
        raise MLError(
            "Invalid model pipeline"
        )

    feature_schema = metadata["feature_schema"]

    X = prepare_inference_data(
        df,
        feature_schema,
        allow_extra_columns
    )

    try:

        predictions = pipeline.predict(X)

    except Exception as error:

        raise MLError(
            f"Prediction failed: {error}"
        ) from error

    prediction_df = pd.DataFrame(
        {"prediction": predictions},
        index=df.index
    )

    return {
        "model_name": metadata["model_name"],

        "task": metadata["config"]["task"],

        "target": metadata["config"]["target"],

        "input_rows": len(df),

        "prediction_count": len(predictions),

        "predictions": prediction_df,

        "execution_time_seconds": round(
            perf_counter() - start,
            6
        )
    }