import json
import math
from time import perf_counter

import pandas as pd

from .query_schemas import AnalyticalQuery
from ..session import Sessiondata
from ..guardrails.base import GuardrailError


class QueryExecutor:

    def __init__(
        self,
        session: Sessiondata
    ) -> None:

        self.session = session

    def validate(
        self,
        query: AnalyticalQuery,
        df: pd.DataFrame
    ) -> None:

        referenced_columns = (
            query.columns
            + query.group_by
            + [f.column for f in query.filters]
        )

        for column in referenced_columns:

            if column not in df.columns:
                raise GuardrailError(
                    f"Column not found: {column}"
                )

        if len(set(query.columns)) != len(query.columns):
            raise GuardrailError("Duplicate selected columns")

        if len(set(query.group_by)) != len(query.group_by):
            raise GuardrailError("Duplicate grouping columns")

        if query.operation in ("aggregate", "groupby"):

            if not query.aggregation:
                raise GuardrailError(
                    "Aggregation function required"
                )

            if not query.columns:
                raise GuardrailError(
                    "Aggregation columns required"
                )

            if query.aggregation in (
                "mean", "median", "sum", "std"
            ):

                for column in query.columns:

                    if not pd.api.types.is_numeric_dtype(
                        df[column]
                    ):
                        raise GuardrailError(
                            f"Numeric column required: {column}"
                        )

        if query.operation == "groupby":

            if not query.group_by:
                raise GuardrailError(
                    "Grouping columns required"
                )

            if set(query.columns) & set(query.group_by):
                raise GuardrailError(
                    "Grouping and aggregation columns overlap"
                )

        elif query.group_by:
            raise GuardrailError(
                "Grouping is only supported for groupby"
            )

        if query.operation == "correlation":

            if len(query.columns) < 2:
                raise GuardrailError(
                    "Correlation requires at least two columns"
                )

            for column in query.columns:

                if not pd.api.types.is_numeric_dtype(
                    df[column]
                ):
                    raise GuardrailError(
                        f"Numeric column required: {column}"
                    )

        for condition in query.filters:

            if isinstance(condition.value, float):
                if not math.isfinite(condition.value):
                    raise GuardrailError(
                        "Filter value must be finite"
                    )

    def _apply_filters(
        self,
        df: pd.DataFrame,
        query: AnalyticalQuery
    ) -> pd.DataFrame:

        operators = {
            "eq": lambda s, v: s == v,
            "ne": lambda s, v: s != v,
            "gt": lambda s, v: s > v,
            "gte": lambda s, v: s >= v,
            "lt": lambda s, v: s < v,
            "lte": lambda s, v: s <= v
        }

        for condition in query.filters:

            try:
                mask = operators[condition.operator](
                    df[condition.column],
                    condition.value
                )

                df = df.loc[mask.fillna(False)]

            except (TypeError, ValueError) as error:

                raise GuardrailError(
                    f"Invalid filter on {condition.column}"
                ) from error

        return df

    def execute(
        self,
        query: AnalyticalQuery
    ) -> dict:

        start = perf_counter()

        df = self.session.get_working_df()

        self.validate(query, df)

        df = self._apply_filters(df, query)

        matched_rows = len(df)

        operation = query.operation

        if operation == "aggregate":

            result = (
                df[query.columns]
                .agg(query.aggregation)
                .to_frame(name=query.aggregation)
                .rename_axis("column")
                .reset_index()
            )

        elif operation == "groupby":

            result = (
                df.groupby(
                    query.group_by,
                    dropna=False,
                    observed=True
                )[query.columns]
                .agg(query.aggregation)
                .reset_index()
            )

        elif operation == "correlation":

            result = (
                df[query.columns]
                .corr()
                .rename_axis("column")
                .reset_index()
            )

        elif operation == "describe":

            selected = (
                df[query.columns]
                if query.columns
                else df
            )

            result = (
                selected.describe(include="all")
                .rename_axis("statistic")
                .reset_index()
            )

        elif operation == "select":

            result = (
                df[query.columns]
                if query.columns
                else df
            )

        elif operation == "count":

            result = pd.DataFrame({
                "count": [len(df)]
            })

        else:

            raise GuardrailError(
                f"Unsupported query: {operation}"
            )

        if query.sort_by is not None:

            if query.sort_by not in result.columns:
                raise GuardrailError(
                    f"Invalid sort column: {query.sort_by}"
                )

            result = result.sort_values(
                by=query.sort_by,
                ascending=query.ascending
            )

        total_result_rows = len(result)

        result = result.head(query.limit)

        elapsed = perf_counter() - start

        return {
            "objective": query.objective,
            "operation": operation,
            "matched_rows": matched_rows,
            "total_result_rows": total_result_rows,
            "returned_rows": len(result),
            "truncated": total_result_rows > len(result),
            "result": json.loads(
                result.to_json(
                    orient="records",
                    date_format="iso"
                )
            ),
            "execution_time_ms": round(
                elapsed * 1000, 4
            )
        }