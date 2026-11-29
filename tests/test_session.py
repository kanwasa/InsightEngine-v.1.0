import pandas as pd
import pytest

from insight_engine import InsightEngine


@pytest.fixture
def engine(tmp_path):

    df = pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [25, None, 35],
        "salary": [30000, 45000, 60000]
    })

    filepath = tmp_path / "sample.csv"

    df.to_csv(filepath, index=False)

    return InsightEngine(
        filepath,
        registry_path=tmp_path / "models"
    )


def test_dataset_loading(engine):

    df = engine.get_data()

    assert df.shape == (3, 3)

    assert list(df.columns) == [
        "name",
        "age",
        "salary"
    ]


def test_raw_data_isolation(engine):

    df = engine.get_data(raw=True)

    df["new_column"] = 100

    assert "new_column" not in (
        engine.get_data(raw=True).columns
    )


def test_working_data_isolation(engine):

    df = engine.get_data()

    df["new_column"] = 100

    assert "new_column" not in (
        engine.get_data().columns
    )


def test_diagnostics(engine):

    report = engine.diagnose()

    assert report["overview"]["rows"] == 3

    assert report["missing_values"][
        "age"
    ]["missing_count"] == 1


def test_reset(engine):

    from insight_engine.analysis.schemas import (
        ExecutionPlan,
        Operation
    )

    plan = ExecutionPlan(
        objective="Fill missing ages",
        operations=[
            Operation(
                operation="fill_missing",
                parameters={
                    "column": "age",
                    "strategy": "median"
                },
                reason="Handle missing values"
            )
        ]
    )

    engine.execute(plan)

    assert engine.get_data()["age"].isna().sum() == 0

    engine.reset()

    pd.testing.assert_frame_equal(
        engine.get_data(),
        engine.get_data(raw=True)
    )


def test_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        InsightEngine(
            tmp_path / "nonexistent.csv"
        )