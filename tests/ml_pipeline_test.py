import pandas as pd

from insight_engine.ml.base import (
    MLConfig,
    MLError
)

from insight_engine.ml.pipeline import (
    build_pipeline,
    get_feature_types
)


df = pd.DataFrame({
    "age": [22, 25, None, 35, 40, 45],
    "experience": [1, 3, 5, 10, 15, 20],
    "department": [
        "IT",
        "HR",
        "IT",
        "Finance",
        "HR",
        "Finance"
    ],
    "salary": [
        25000,
        32000,
        40000,
        55000,
        70000,
        85000
    ]
})


X = df.drop(columns=["salary"])
y = df["salary"]


config = MLConfig(
    target="salary",
    task="regression",
    model="linear_regression"
)


feature_types = get_feature_types(X)

print("Feature types:")
print(feature_types)


pipeline = build_pipeline(X, config)

print("\nPipeline:")
print(pipeline)


pipeline.fit(X, y)


new_data = pd.DataFrame({
    "age": [30, None],
    "experience": [7, 12],
    "department": ["IT", "Marketing"]
})


predictions = pipeline.predict(new_data)

print("\nPredictions:")
print(predictions)


assert len(predictions) == 2

assert feature_types["numeric"] == [
    "age",
    "experience"
]

assert feature_types["categorical"] == [
    "department"
]


# Test incompatible model configuration

invalid_config = MLConfig(
    target="salary",
    task="regression",
    model="logistic_regression"
)

try:
    build_pipeline(X, invalid_config)

except MLError:
    print("\nInvalid model correctly rejected")

else:
    raise AssertionError(
        "Incompatible model was not rejected"
    )


print("\nML pipeline test passed.")