import json

from insight_engine.session import Sessiondata
from insight_engine.analysis.schemas import ExecutionPlan
from insight_engine.analysis.executor import (
    ExecutionEngine,
    ExecutionError
)
from insight_engine.guardrails.base import GuardrailError


session = Sessiondata("src/sample.csv")

engine = ExecutionEngine(session)

original = session.get_raw_df()

plan = ExecutionPlan(
    objective="Clean the dataset",
    operations=[
        {
            "operation": "fill_missing",
            "parameters": {
                "column": "age",
                "strategy": "median"
            },
            "reason": "Handle missing age values"
        },
        {
            "operation": "drop_duplicates",
            "parameters": {},
            "reason": "Remove redundant records"
        }
    ]
)


# Test 1: Preview

preview = engine.preview(plan)

print(json.dumps(preview, indent=4))

assert session.get_working_df().equals(original)

print("\nTest 1 passed: Preview preserves session")


# Test 2: Approval enforcement

try:
    engine.execute(plan)

except GuardrailError:
    print("Test 2 passed: Approval enforced")

else:
    raise AssertionError("Approval was bypassed")

assert session.get_working_df().equals(original)


# Test 3: Approved execution

result = engine.execute(
    plan,
    approved=True
)

assert result["status"] == "committed"

assert session.get_working_df()["age"].isna().sum() == 0

assert session.get_raw_df().equals(original)

print("Test 3 passed: Approved execution")


# Test 4: Execution history

history = engine.get_history()

assert len(history) == 1

print("Test 4 passed: Execution history")


# Test 5: Transactional failure

before_failure = session.get_working_df()

invalid_plan = ExecutionPlan(
    objective="Test transactional failure",
    operations=[
        {
            "operation": "rename_column",
            "parameters": {
                "column": "age",
                "new_name": "customer_age"
            },
            "reason": "Rename age column"
        },
        {
            "operation": "fill_missing",
            "parameters": {
                "column": "name",
                "strategy": "mean"
            },
            "reason": "Invalid numerical operation"
        }
    ]
)

try:
    engine.execute(invalid_plan)

except ExecutionError:
    print("Test 5 passed: Failed plan discarded")

else:
    raise AssertionError("Invalid operation succeeded")

assert session.get_working_df().equals(before_failure)

assert len(engine.get_history()) == 1


# Test 6: Reset

session.reset()

assert session.get_working_df().equals(original)

print("Test 6 passed: Session reset")

print("\nAll execution engine tests passed")