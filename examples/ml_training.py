import json
from insight_engine.ml.registry import ModelRegistry
from insight_engine.session import Sessiondata
from insight_engine.ml.base import MLConfig
from insight_engine.ml.training import train_model


filepath = input(
    "Enter dataset path: "
).strip()

session = Sessiondata(filepath)

df = session.get_raw_df()

print("\nAvailable columns:")

print(df.columns.tolist())


target = input(
    "\nEnter target column: "
).strip()

task = input(
    "Task (classification/regression): "
).strip().lower()

print("\nAvailable models:")

if task == "classification":

    print("logistic_regression")
    print("random_forest")

elif task == "regression":

    print("linear_regression")
    print("random_forest")


model = input(
    "\nSelect model: "
).strip().lower()


try:

    config = MLConfig(
        target=target,
        task=task,
        model=model
    )

    result = train_model(
        df,
        config
    )

    metadata = {
        key: value
        for key, value in result.items()
        if key != "pipeline"
    }

    print("\nTraining results:")

    save_choice = input(
        "\nSave trained model? (y/n): "
    ).strip().lower()

    if save_choice == "y":

        model_name = input(
            "Enter model name: "
        ).strip()

        registry = ModelRegistry("models")

        saved_metadata = registry.save(
            model_name,
            result
        )

        print(
            f"\nModel saved successfully: "
            f"{saved_metadata['model_name']}"
        )

    print(
        json.dumps(
            metadata,
            indent=4,
            allow_nan=False
        )
    )

except Exception as error:

    print(f"\nTraining failed: {error}")