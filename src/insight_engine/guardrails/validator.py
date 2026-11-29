import math

import pandas as pd

from .base import BaseGuardrail, GuardrailError
from .policy import GuardrailPolicy
from ..analysis.schemas import ExecutionPlan


class PlanValidator(BaseGuardrail):

    def __init__(
        self,
        policy: GuardrailPolicy | None = None
    ) -> None:

        self.policy = policy or GuardrailPolicy()

    def validate(
        self,
        plan: ExecutionPlan,
        df: pd.DataFrame
    ) -> None:

        if len(plan.operations) > self.policy.MAX_OPERATIONS:
            raise GuardrailError(
                "Maximum operation limit exceeded"
            )

        columns = set(df.columns)

        for step in plan.operations:

            operation = step.operation
            params = step.parameters

            if operation not in self.policy.ALLOWED_OPERATIONS:
                raise GuardrailError(
                    f"Operation not allowed: {operation}"
                )

            required = self.policy.REQUIRED_PARAMETERS[operation]

            optional = self.policy.OPTIONAL_PARAMETERS.get(
                operation, set()
            )

            provided = set(params)

            if not required.issubset(provided):
                raise GuardrailError(
                    f"Missing parameters: {required - provided}"
                )

            unexpected = provided - required - optional

            if unexpected:
                raise GuardrailError(
                    f"Unexpected parameters: {unexpected}"
                )

            if "column" in params:

                column = params["column"]

                if not isinstance(column, str):
                    raise GuardrailError(
                        "Column name must be a string"
                    )

                if column not in columns:
                    raise GuardrailError(
                        f"Column not found: {column}"
                    )

            if operation == "fill_missing":

                strategy = params["strategy"]

                if (
                    not isinstance(strategy, str)
                    or strategy not in
                    self.policy.ALLOWED_FILL_STRATEGIES
                ):
                    raise GuardrailError(
                        f"Invalid fill strategy: {strategy}"
                    )

                if strategy == "constant":

                    value = params.get("value")

                    if type(value) not in (
                        str, int, float, bool
                    ):
                        raise GuardrailError(
                            "Constant strategy requires "
                            "a scalar value"
                        )

                    if isinstance(value, float):
                        if not math.isfinite(value):
                            raise GuardrailError(
                                "Fill value must be finite"
                            )

                elif "value" in params:
                    raise GuardrailError(
                        "Value is only allowed with "
                        "the constant strategy"
                    )

            elif operation == "convert_dtype":

                dtype = params["dtype"]

                if (
                    not isinstance(dtype, str)
                    or dtype not in self.policy.ALLOWED_DTYPES
                ):
                    raise GuardrailError(
                        f"Unsupported dtype: {dtype}"
                    )

            elif operation == "rename_column":

                new_name = params["new_name"]

                if (
                    not isinstance(new_name, str)
                    or not new_name.strip()
                ):
                    raise GuardrailError(
                        "Invalid new column name"
                    )

                if new_name in columns:
                    raise GuardrailError(
                        f"Column already exists: {new_name}"
                    )

                columns.remove(params["column"])
                columns.add(new_name)

            elif operation == "drop_column":

                columns.remove(params["column"])

                if not columns:
                    raise GuardrailError(
                        "Cannot remove all columns"
                    )

    def requires_approval(
        self,
        plan: ExecutionPlan
    ) -> bool:

        return any(
            self.policy.requires_approval(step.operation)
            for step in plan.operations
        )