"""Run the InsightEngine offline demo from the repository root.

Install the SDK once: python -m pip install -e .
Preview:               python examples/offline_demo.py
Apply to this session: python examples/offline_demo.py --apply

This demo uses the project's real validation and execution components, with
fixed query/plan objects instead of an LLM. No Ollama server, model download,
API key or external data is needed. The Ollama client is an SDK dependency
but is not called. The fixture is synthetic and changes are in memory only.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from insight_engine import GuardrailError
from insight_engine.analysis.executor import ExecutionEngine
from insight_engine.analysis.query_executor import QueryExecutor
from insight_engine.analysis.query_schemas import AnalyticalQuery
from insight_engine.analysis.schemas import ExecutionPlan, Operation
from insight_engine.data.diagnostics import DataDiagnostics
from insight_engine.session import Sessiondata

SAMPLE = """order_id,region,revenue
1001,Berlin,120
1002,Berlin,80
1002,Berlin,80
1003,Dublin,50
1004,Dublin,
1005,Dublin,150
"""


def show(title: str, value: object) -> None:
    print(f"\n{title}\n{json.dumps(value, indent=2, ensure_ascii=True)}")


def run_demo(apply: bool) -> None:
    with TemporaryDirectory(prefix="insightengine-demo-") as directory:
        sample = Path(directory) / "orders.csv"
        sample.write_text(SAMPLE, encoding="utf-8")
        session = Sessiondata(sample)
        execution = ExecutionEngine(session)
        analytics = QueryExecutor(session)

        overview = DataDiagnostics(session.get_raw_df())
        show(
            "1. Diagnose the synthetic input",
            {
                "rows": overview.get_overview()["rows"],
                "duplicate_rows": overview.get_duplicates()["duplicate_count"],
                "missing_revenue": overview.get_missing_values()["revenue"]["missing_count"],
            },
        )
        query = AnalyticalQuery(
            objective="Total recorded revenue by region",
            operation="groupby",
            group_by=["region"],
            columns=["revenue"],
            aggregation="sum",
            sort_by="region",
        )
        show("2. Run a read-only query (before cleanup)", analytics.execute(query)["result"])

        plan = ExecutionPlan(
            objective="Remove duplicate records and impute missing revenue",
            operations=[
                Operation(operation="drop_duplicates", reason="Remove exact duplicate rows."),
                Operation(
                    operation="fill_missing",
                    parameters={"column": "revenue", "strategy": "median"},
                    reason="Illustrate median imputation on synthetic data.",
                ),
            ],
        )
        preview = execution.preview(plan)
        show(
            "3. Preview the plan without changing the session",
            {
                "requires_approval": preview["requires_approval"],
                "operations": [step.operation for step in plan.operations],
                "changes": preview["changes"],
                "working_rows_after_preview": len(session.get_working_df()),
            },
        )
        if not apply:
            try:
                execution.execute(plan)
            except GuardrailError as error:
                print(f"\n4. Apply blocked: {error}")
                print("   Run again with --apply to approve changes in a fresh in-memory session.")
                return
            raise RuntimeError("The approval guard did not block the plan.")

        result = execution.execute(plan, approved=True)
        print(f"\n4. Approved plan: {result['status']} (history entries: {len(execution.get_history())})")
        show("5. Rerun the query (includes imputed revenue)", analytics.execute(query)["result"])
        print(f"\nRaw rows: {len(session.get_raw_df())}; working rows: {len(session.get_working_df())}.")
        print("No data was saved. Imputation here is for demonstration, not accounting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="approve the previewed plan in memory")
    run_demo(parser.parse_args().apply)
