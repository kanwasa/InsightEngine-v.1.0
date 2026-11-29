import json

from insight_engine.session import Sessiondata
from insight_engine.data.context import DataContext
from insight_engine.analysis.ollama_client import OllamaClient
from insight_engine.analysis.executor import ExecutionEngine


session = Sessiondata("src/sample.csv")

llm = OllamaClient()

engine = ExecutionEngine(session)

context = DataContext(
    session.get_working_df()
)

request = input("What would you like to do with your dataset? ")

print("\nGenerating execution plan...")

plan = llm.generate_plan(
    user_request=request,
    dataset_context=context.build_context()
)

print("\nProposed plan:")
print(plan.model_dump_json(indent=4))

preview = engine.preview(plan)

print("\nTransformation preview:")
print(json.dumps(preview, indent=4))

if not plan.operations:
    print("\nNo transformations recommended.")

else:
    approval = input(
        "\nApply this plan? (y/n): "
    ).strip().lower()

    if approval == "y":

        result = engine.execute(
            plan,
            approved=True
        )

        print("\nExecution result:")
        print(json.dumps(result, indent=4))

        print("\nUpdated dataset:")
        print(session.get_working_df())

    else:
        print("\nPlan rejected. Dataset unchanged.")