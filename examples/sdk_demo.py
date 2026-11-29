import json

from insight_engine import InsightEngine


def main():

    filepath = input(
        "Enter dataset path: "
    ).strip()

    engine = InsightEngine(filepath)

    print("\nDataset preview:")

    print(engine.get_data().head())


    # Diagnostics

    print("\nDataset diagnostics:")

    print(
        json.dumps(
            engine.diagnose(),
            indent=4
        )
    )


    # AI preprocessing

    request = input(
        "\nDescribe preprocessing requirements "
        "(press Enter to skip): "
    ).strip()

    if request:

        plan = engine.generate_plan(request)

        print("\nGenerated plan:")

        print(
            plan.model_dump_json(indent=4)
        )

        preview = engine.preview(plan)

        print("\nPreview:")

        print(
            json.dumps(
                preview,
                indent=4
            )
        )

        approved = input(
            "\nExecute plan? (y/n): "
        ).strip().lower() == "y"

        if approved:

            result = engine.execute(
                plan,
                approved=True
            )

            print(
                json.dumps(
                    result,
                    indent=4
                )
            )


    # Natural language analytics

    while True:

        request = input(
            "\nAsk an analytical question "
            "(or type exit): "
        ).strip()

        if request.lower() in {
            "exit",
            "quit"
        }:
            break

        if not request:
            continue

        try:

            result = engine.analyze(request)

            print(
                json.dumps(
                    result,
                    indent=4
                )
            )

        except Exception as error:

            print(f"Analysis failed: {error}")


    print("\nFinal dataset:")

    print(engine.get_data().head())


if __name__ == "__main__":
    main()