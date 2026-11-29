import json

from sklearn.datasets import (
    load_iris,
    load_diabetes
)

from insight_engine.ml.base import (
    MLConfig,
    MLError
)

from insight_engine.ml.training import train_model


def print_result(result):

    metadata = {
        key: value
        for key, value in result.items()
        if key != "pipeline"
    }

    print(
        json.dumps(
            metadata,
            indent=4,
            allow_nan=False
        )
    )


# -------------------------------
# Classification test
# -------------------------------

classification_df = load_iris(
    as_frame=True
).frame

classification_config = MLConfig(
    target="target",
    task="classification",
    model="random_forest"
)

classification_result = train_model(
    classification_df,
    classification_config
)

print("\nClassification results:")

print_result(
    classification_result
)

assert (
    0 <= classification_result[
        "metrics"
    ]["accuracy"] <= 1
)

assert (
    "target" not in classification_result[
        "feature_schema"
    ]["columns"]
)

assert (
    classification_result["dataset"][
        "training_rows"
    ]
    +
    classification_result["dataset"][
        "testing_rows"
    ]
    == len(classification_df)
)


# -------------------------------
# Regression test
# -------------------------------

regression_df = load_diabetes(
    as_frame=True
).frame

regression_config = MLConfig(
    target="target",
    task="regression",
    model="linear_regression"
)

regression_result = train_model(
    regression_df,
    regression_config
)

print("\nRegression results:")

print_result(
    regression_result
)

assert regression_result[
    "metrics"
]["mae"] >= 0

assert regression_result[
    "metrics"
]["rmse"] >= 0


# -------------------------------
# Invalid target test
# -------------------------------

invalid_config = MLConfig(
    target="unknown_column",
    task="regression"
)

try:

    train_model(
        regression_df,
        invalid_config
    )

except MLError as error:

    print(
        "\nInvalid target correctly rejected:",
        error
    )

else:

    raise AssertionError(
        "Invalid target was not rejected"
    )


print("\nML training tests passed.")