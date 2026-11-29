from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


OperationName = Literal[
    "drop_duplicates",
    "drop_missing",
    "fill_missing",
    "drop_column",
    "rename_column",
    "convert_dtype"
]


class Operation(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    operation: OperationName
    parameters: dict = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=1000)


class ExecutionPlan(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    objective: str = Field(min_length=1, max_length=1000)

    operations: list[Operation] = Field(
        max_length=20
    )