import json

from insight_engine.session import Sessiondata
from insight_engine.ml.registry import ModelRegistry
from insight_engine.ml.inference import predict


def main():

    registry = ModelRegistry("models")

    models = registry.list_models()

    if not models:

        print("No saved models available.")
        return

    print("\nAvailable models:")

    for model in models:
        print(f"- {model}")

    model_name = input(
        "\nSelect model: "
    ).strip()

    try:

        metadata = registry.get_metadata(
            model_name
        )

        print("\nModel metadata:")

        print(
            json.dumps(
                metadata,
                indent=4
            )
        )

        trust_choice = input(
            "\nDo you trust this model artifact? "
            "(y/n): "
        ).strip().lower()

        if trust_choice != "y":

            print("Model loading cancelled.")
            return

        saved_model = registry.load(
            model_name,
            trusted=True
        )

        filepath = input(
            "\nEnter inference dataset path: "
        ).strip()

        session = Sessiondata(filepath)

        df = session.get_raw_df()

        allow_extra = input(
            "\nIgnore extra columns? (y/n): "
        ).strip().lower() == "y"

        result = predict(
            saved_model,
            df,
            allow_extra_columns=allow_extra
        )

        print("\nPrediction summary:")

        summary = {
            key: value
            for key, value in result.items()
            if key != "predictions"
        }

        print(
            json.dumps(
                summary,
                indent=4
            )
        )

        print("\nPredictions:")

        print(
            result["predictions"].head(20)
        )

        save_choice = input(
            "\nExport predictions to CSV? "
            "(y/n): "
        ).strip().lower()

        if save_choice == "y":

            output_path = input(
                "Enter output CSV path: "
            ).strip()

            if not output_path.lower().endswith(".csv"):
                raise ValueError(
                    "Output path must end with .csv"
                )

            result["predictions"].to_csv(
                output_path,
                index=False,
                mode="x"
            )

            print(
                f"\nPredictions saved to: "
                f"{output_path}"
            )

    except Exception as error:

        print(
            f"\nInference failed: {error}"
        )


if __name__ == "__main__":
    main()