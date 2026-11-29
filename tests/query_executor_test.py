import json

from insight_engine.session import Sessiondata
from insight_engine.analysis.query_schemas import (
    AnalyticalQuery
)
from insight_engine.analysis.query_executor import (
    QueryExecutor
)


session = Sessiondata("src/sample.csv")

executor = QueryExecutor(session)

original = session.get_working_df()


# Test 1: Average salary

query = AnalyticalQuery(
    objective="Calculate average salary",
    operation="aggregate",
    columns=["salary"],
    aggregation="mean"
)

result = executor.execute(query)

print(json.dumps(result, indent=4))

expected = original["salary"].mean()

actual = result["result"][0]["mean"]

assert abs(actual - expected) < 0.000001

print("Test 1 passed: Aggregation")


# Test 2: Filter and count

query = AnalyticalQuery(
    objective="Count employees older than 30",
    operation="count",
    filters=[
        {
            "column": "age",
            "operator": "gt",
            "value": 30
        }
    ]
)

result = executor.execute(query)

expected = int((original["age"] > 30).sum())

assert result["result"][0]["count"] == expected

print("Test 2 passed: Filtering and counting")


# Test 3: Top five salaries

query = AnalyticalQuery(
    objective="Find top five salaries",
    operation="select",
    columns=["name", "salary"],
    sort_by="salary",
    ascending=False,
    limit=5
)

result = executor.execute(query)

assert result["returned_rows"] <= 5

print(json.dumps(result, indent=4))

print("Test 3 passed: Sorting and limiting")


# Test 4: Correlation

query = AnalyticalQuery(
    objective="Correlation between age and salary",
    operation="correlation",
    columns=["age", "salary"]
)

result = executor.execute(query)

print(json.dumps(result, indent=4))

assert result["returned_rows"] == 2

print("Test 4 passed: Correlation")


# Test 5: Dataset preservation

assert session.get_working_df().equals(original)

print("Test 5 passed: Dataset unchanged")

print("\nAll analytical executor tests passed")