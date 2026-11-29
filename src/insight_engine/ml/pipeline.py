import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from .base import MLConfig, MLError


def get_feature_types(
    X: pd.DataFrame
) -> dict:

    numeric_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=[
            "object",
            "category",
            "string",
            "bool"
        ]
    ).columns.tolist()

    supported_columns = (
        numeric_columns + categorical_columns
    )

    unsupported_columns = [
        column
        for column in X.columns
        if column not in supported_columns
    ]

    if unsupported_columns:
        raise MLError(
            f"Unsupported feature types: "
            f"{unsupported_columns}"
        )

    if not supported_columns:
        raise MLError(
            "No supported features found"
        )

    return {
        "numeric": numeric_columns,
        "categorical": categorical_columns
    }


def build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = True
) -> ColumnTransformer:

    feature_types = get_feature_types(X)

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(
        steps=numeric_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    transformers = []

    if feature_types["numeric"]:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                feature_types["numeric"]
            )
        )

    if feature_types["categorical"]:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                feature_types["categorical"]
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def build_estimator(config: MLConfig):

    if config.task == "classification":

        if config.model == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                random_state=config.random_state
            )

        if config.model == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                random_state=config.random_state
            )

    elif config.task == "regression":

        if config.model == "linear_regression":
            return LinearRegression()

        if config.model == "random_forest":
            return RandomForestRegressor(
                n_estimators=100,
                random_state=config.random_state
            )

    raise MLError(
        f"Model '{config.model}' is incompatible "
        f"with task '{config.task}'"
    )


def build_pipeline(
    X: pd.DataFrame,
    config: MLConfig
) -> Pipeline:

    if config.target in X.columns:
        raise MLError(
            "Target column must not be included "
            "in the feature DataFrame"
        )

    preprocessor = build_preprocessor(
        X,
        scale_numeric=config.scale_numeric
    )

    estimator = build_estimator(config)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator)
        ]
    )