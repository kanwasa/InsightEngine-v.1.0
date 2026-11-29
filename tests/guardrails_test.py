from pydantic import ValidationError

from insight_engine.session import Sessiondata
from insight_engine.analysis.schemas import ExecutionPlan
from insight_engine.guardrails.validator import PlanValidator
from insight_engine.guardrails.base import GuardrailError


session = Sessiondata("src/sample.csv")

df = session.get_working_df()

validator = PlanValidator()


# Test 1: Valid operation

plan = ExecutionPlan(
    objective="Handle missing values",
    operations=[
        {
            "operation": "fill_missing",
            "parameters": {
                "column": "age",
                "strategy": "median"
            },
            "reason": "Handle missing age values"
        }
    ]
)

validator.validate(plan, df)

assert not validator.requires_approval(plan)

print("Test 1 passed: Valid operation")


# Test 2: Invalid column

invalid_plan = ExecutionPlan(
    objective="Remove missing values",
    operations=[
        {
            "operation": "drop_missing",
            "parameters": {
                "column": "unknown_column"
            },
            "reason": "Remove incomplete records"
        }
    ]
)

try:
    validator.validate(invalid_plan, df)

except GuardrailError as error:
    print("Test 2 passed:", error)

else:
    raise AssertionError("Invalid column was accepted")


# Test 3: Destructive operation

destructive_plan = ExecutionPlan(
    objective="Remove redundant records",
    operations=[
        {
            "operation": "drop_duplicates",
            "parameters": {},
            "reason": "Remove duplicate rows"
        }
    ]
)

validator.validate(destructive_plan, df)

assert validator.requires_approval(destructive_plan)

print("Test 3 passed: Approval required")


# Test 4: Unsupported operation

try:
    ExecutionPlan(
        objective="Execute arbitrary code",
        operations=[
            {
                "operation": "execute_python",
                "parameters": {
                    "code": "print('hello')"
                },
                "reason": "Execute code"
            }
        ]
    )

except ValidationError:
    print("Test 4 passed: Unsupported operation rejected")

else:
    raise AssertionError("Unsupported operation accepted")


print("\nAll guardrail tests passed")