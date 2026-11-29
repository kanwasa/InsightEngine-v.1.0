import json

from insight_engine.session import Sessiondata
from insight_engine.data.context import DataContext
from insight_engine.analysis.query_planner import QueryPlanner
from insight_engine.analysis.query_executor import QueryExecutor


session = Sessiondata("src/sample.csv")

planner = QueryPlanner()

executor = QueryExecutor(session)

context = DataContext(
    session.get_working_df()
).build_context()


while True:

    request = input(
        "\nAsk a question about your dataset: "
    ).strip()

    if request.lower() in ("exit", "quit"):
        break

    if not request:
        continue

    try:

        query = planner.generate_query(
            user_request=request,
            dataset_context=context
        )

        print("\nGenerated analytical query:")

        print(query.model_dump_json(indent=4))

        result = executor.execute(query)

        print("\nAnalytical result:")

        print(json.dumps(result, indent=4))

    except Exception as error:

        print(f"\nError: {error}")