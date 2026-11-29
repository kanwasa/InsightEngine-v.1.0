import numpy as np

from tempfile import TemporaryDirectory
from sklearn.datasets import load_iris

from insight_engine.ml.base import (
    MLConfig,
    MLError
)

from insight_engine.ml.training import train_model
from insight_engine.ml.registry import ModelRegistry
from insight_engine.ml.inference import predict


df = load_iris(
    as_frame=True
).frame


config = MLConfig(
    target="target",
    task="classification",
    model="random_forest"
)


training_result = train_model(
    df,
    config
)


with TemporaryDirectory() as temp_dir:

    registry = ModelRegistry(temp_dir)

    registry.save(
        "iris_model_v1",
        training_result
    )

    saved_model = registry.load(
        "iris_model_v1",
        trusted=True
    )

    X = df.drop(
        columns=["target"]
    ).head(10)


    # Test normal inference

    result = predict(
        saved_model,
        X
    )

    print("\nPredictions:")
    print(result["predictions"])

    assert result["prediction_count"] == len(X)

    original_predictions = training_result[
        "pipeline"
    ].predict(X)

    np.testing.assert_array_equal(
        original_predictions,
        result["predictions"]["prediction"].to_numpy()
    )

    print("\nNormal inference passed")


    # Test reordered columns

    reordered_X = X[
        list(reversed(X.columns))
    ]

    reordered_result = predict(
        saved_model,
        reordered_X
    )

    np.testing.assert_array_equal(
        result["predictions"].to_numpy(),
        reordered_result["predictions"].to_numpy()
    )

    print("Column reordering passed")


    # Test missing features

    missing_X = X.drop(
        columns=[X.columns[0]]
    )

    try:

        predict(saved_model, missing_X)

    except MLError:

        print("Missing feature correctly rejected")

    else:

        raise AssertionError(
            "Missing feature was not rejected"
        )


    # Test incompatible data types

    invalid_X = X.copy()

    invalid_X[X.columns[0]] = (
        invalid_X[X.columns[0]].astype(str)
    )

    try:

        predict(saved_model, invalid_X)

    except MLError:

        print("Invalid dtype correctly rejected")

    else:

        raise AssertionError(
            "Invalid dtype was not rejected"
        )


    # Test extra columns

    extra_X = X.copy()

    extra_X["extra_column"] = 100

    try:

        predict(saved_model, extra_X)

    except MLError:

        print("Extra column correctly rejected")

    else:

        raise AssertionError(
            "Extra column was not rejected"
        )


    # Explicitly allow extra columns

    extra_result = predict(
        saved_model,
        extra_X,
        allow_extra_columns=True
    )

    np.testing.assert_array_equal(
        result["predictions"].to_numpy(),
        extra_result["predictions"].to_numpy()
    )

    print("Optional extra column handling passed")


print("\nML inference tests passed.")