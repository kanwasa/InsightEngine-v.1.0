import json
import numpy as np

from tempfile import TemporaryDirectory

from sklearn.datasets import load_iris

from insight_engine.ml.base import (
    MLConfig,
    MLError
)

from insight_engine.ml.training import train_model
from insight_engine.ml.registry import ModelRegistry


df = load_iris(
    as_frame=True
).frame


config = MLConfig(
    target="target",
    task="classification",
    model="random_forest"
)


result = train_model(
    df,
    config
)


with TemporaryDirectory() as temp_dir:

    registry = ModelRegistry(temp_dir)

    # Save model

    metadata = registry.save(
        "iris_model_v1",
        result
    )

    print("\nSaved model metadata:")

    print(
        json.dumps(
            metadata,
            indent=4
        )
    )


    # List models

    models = registry.list_models()

    print("\nAvailable models:")
    print(models)

    assert "iris_model_v1" in models


    # Retrieve metadata

    saved_metadata = registry.get_metadata(
        "iris_model_v1"
    )

    assert (
        saved_metadata["config"]["target"]
        == "target"
    )


    # Load model

    loaded_model = registry.load(
        "iris_model_v1",
        trusted=True
    )


    # Compare predictions before and after saving

    X = df.drop(
        columns=["target"]
    ).head(10)

    original_predictions = result[
        "pipeline"
    ].predict(X)

    loaded_predictions = loaded_model[
        "pipeline"
    ].predict(X)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions
    )

    print(
        "\nOriginal and loaded model "
        "predictions are identical"
    )


    # Test duplicate model rejection

    try:

        registry.save(
            "iris_model_v1",
            result
        )

    except MLError:

        print(
            "\nDuplicate model correctly rejected"
        )

    else:

        raise AssertionError(
            "Duplicate model was not rejected"
        )


    # Test untrusted loading

    try:

        registry.load(
            "iris_model_v1"
        )

    except MLError:

        print(
            "\nUntrusted loading correctly rejected"
        )

    else:

        raise AssertionError(
            "Untrusted loading was not rejected"
        )


    # Test invalid model path

    try:

        registry.get_metadata(
            "../outside"
        )

    except MLError:

        print(
            "\nInvalid model path correctly rejected"
        )

    else:

        raise AssertionError(
            "Invalid path was not rejected"
        )


print("\nML registry tests passed.")