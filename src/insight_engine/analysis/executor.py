from datetime import datetime, timezone
from time import perf_counter
from copy import deepcopy

import pandas as pd

from .schemas import ExecutionPlan
from ..session import Sessiondata
from ..data.preprocessing import DataPreprocessor
from ..guardrails.validator import PlanValidator
from ..guardrails.base import GuardrailError


class ExecutionError(RuntimeError):
    pass


class ExecutionEngine:

    def __init__(
        self,
        session: Sessiondata,
        validator: PlanValidator | None = None
    ) -> None:

        self.session = session
        self.validator = validator or PlanValidator()
        self._history = []

    def _run_plan(
        self,
        plan: ExecutionPlan,
        df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list]:

        self.validator.validate(plan, df)

        preprocessor = DataPreprocessor(df)

        registry = {
            "drop_duplicates": preprocessor.drop_duplicates,
            "drop_missing": preprocessor.drop_missing,
            "fill_missing": preprocessor.fill_missing,
            "drop_column": preprocessor.drop_column,
            "rename_column": preprocessor.rename_column,
            "convert_dtype": preprocessor.convert_dtype
        }

        operation_history = []

        for step in plan.operations:

            start = perf_counter()

            try:
                operation = registry[step.operation]
                operation(**step.parameters)

            except Exception as error:
                raise ExecutionError(
                    f"Operation failed: {step.operation}. "
                    f"Reason: {error}"
                ) from error

            elapsed = perf_counter() - start

            operation_history.append({
                "operation": step.operation,
                "parameters": deepcopy(step.parameters),
                "reason": step.reason,
                "execution_time_ms": round(
                    elapsed * 1000, 4
                ),
                "status": "success"
            })

        return (
            preprocessor.get_dataframe(),
            operation_history
        )

    def _summarize_changes(
        self,
        before: pd.DataFrame,
        after: pd.DataFrame
    ) -> dict:

        return {
            "before_shape": {
                "rows": len(before),
                "columns": before.shape[1]
            },
            "after_shape": {
                "rows": len(after),
                "columns": after.shape[1]
            },
            "rows_removed": len(before) - len(after),
            "columns_removed": [
                col for col in before.columns
                if col not in after.columns
            ],
            "columns_added": [
                col for col in after.columns
                if col not in before.columns
            ],
            "missing_values_before": int(
                before.isna().sum().sum()
            ),
            "missing_values_after": int(
                after.isna().sum().sum()
            ),
            "duplicates_before": int(
                before.duplicated().sum()
            ),
            "duplicates_after": int(
                after.duplicated().sum()
            )
        }

    def preview(
        self,
        plan: ExecutionPlan
    ) -> dict:

        before = self.session.get_working_df()

        after, operations = self._run_plan(
            plan, before
        )

        return {
            "objective": plan.objective,
            "status": "preview",
            "requires_approval": (
                self.validator.requires_approval(plan)
            ),
            "changes": self._summarize_changes(
                before, after
            ),
            "operations": operations
        }

    def execute(
        self,
        plan: ExecutionPlan,
        approved: bool = False
    ) -> dict:

        start = perf_counter()

        before = self.session.get_working_df()

        self.validator.validate(plan, before)

        if (
            self.validator.requires_approval(plan)
            and approved is not True
        ):
            raise GuardrailError(
                "Explicit approval required"
            )

        after, operations = self._run_plan(
            plan, before
        )

        changes = self._summarize_changes(
            before, after
        )

        elapsed = perf_counter() - start

        result = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "objective": plan.objective,
            "status": "committed",
            "approved": approved is True,
            "changes": changes,
            "operations": operations,
            "execution_time_ms": round(
                elapsed * 1000, 4
            )
        }

        self.session.update_working_df(after)

        self._history.append(deepcopy(result))

        return result

    def get_history(self) -> list:
        return deepcopy(self._history)