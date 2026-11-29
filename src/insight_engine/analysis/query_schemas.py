from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FilterCondition(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    column: str

    operator: Literal[
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte"
    ]

    value: str | int | float | bool


class AnalyticalQuery(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    objective: str = Field(
        min_length=1,
        max_length=1000
    )

    operation: Literal[
        "aggregate",
        "groupby",
        "correlation",
        "describe",
        "select",
        "count"
    ]

    columns: list[str] = Field(
        default_factory=list
    )

    group_by: list[str] = Field(
        default_factory=list
    )

    aggregation: Literal[
        "mean",
        "median",
        "sum",
        "min",
        "max",
        "count",
        "std",
        "nunique"
    ] | None = None

    filters: list[FilterCondition] = Field(
        default_factory=list,
        max_length=20
    )

    sort_by: str | None = None

    ascending: bool = True

    limit: int = Field(
        default=20,
        ge=1,
        le=100
    )