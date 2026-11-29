import numpy as np
import pandas as pd

from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.datasets import load_iris

from insight_engine import InsightEngine
from insight_engine.analysis.schemas import (
    ExecutionPlan,
    Operation
)


with TemporaryDirectory() as temp_dir:

    root = Path(temp_dir)

    dataset_path = root / "iris.csv"

    registry_path = root / "models"

    df = load_iris(
        as_frame=True
    ).frame

    df.to_csv(
        dataset_path,
        index=False
    )


    # Initialize SDK

    engine = InsightEngine(
        dataset_path,
        registry_path=registry_path
    )

    print("SDK initialized")


    # Dataset diagnostics

    report = engine.diagnose()

    assert report["overview"]["rows"] == 150

    print("Diagnostics passed")


    # Dataset isolation

    external_df = engine.get_data()

    external_df["temporary_column"] = 1

    assert (
        "temporary_column"
        not in engine.get_data().columns
    )

    print("Dataset isolation passed")


    # Preprocessing preview and execution

    column = df.columns[0]

    plan = ExecutionPlan(
        objective="Rename a feature",
        operations=[
            Operation(
                operation="rename_column",
                parameters={
                    "column": column,
                    "new_name": "feature_1"
                },
                reason="Test column renaming"
            )
        ]
    )

    preview = engine.preview(plan)

    assert column in engine.get_data().columns

    engine.execute(
        plan,
        approved=True
    )

    assert "feature_1" in engine.get_data().columns

    assert column in engine.get_data(
        raw=True
    ).columns

    print("Preprocessing passed")


    # Execution history

    assert len(engine.get_history()) == 1

    print("Execution history passed")


    # Reset

    engine.reset()

    pd.testing.assert_frame_equal(
        engine.get_data(),
        engine.get_data(raw=True)
    )

    print("Dataset reset passed")


    # Train model

    training_result = engine.train(
        target="target",
        task="classification",
        model="random_forest"
    )

    assert "pipeline" in training_result

    print("Model training passed")


    # Save model

    engine.save_model(
        "iris_model_v1",
        training_result
    )

    assert (
        "iris_model_v1"
        in engine.list_models()
    )

    print("Model persistence passed")


    # Inference

    X = engine.get_data(
        raw=True
    ).drop(
        columns=["target"]
    ).head(10)

    prediction_result = engine.predict(
        "iris_model_v1",
        X,
        trusted=True
    )

    assert (
        prediction_result["prediction_count"]
        == len(X)
    )

    expected = training_result[
        "pipeline"
    ].predict(X)

    np.testing.assert_array_equal(
        expected,
        prediction_result[
            "predictions"
        ]["prediction"].to_numpy()
    )

    print("Model inference passed")


print("\nUnified SDK tests passed.")