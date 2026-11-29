from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


TaskType = Literal[
    "classification",
    "regression"
]

ModelName = Literal[
    "logistic_regression",
    "linear_regression",
    "random_forest"
]


class MLConfig(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    target: str = Field(min_length=1)

    task: TaskType

    model: ModelName = "random_forest"

    test_size: float = Field(
        default=0.2,
        gt=0,
        lt=1
    )

    random_state: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )

    scale_numeric: bool = True


class MLError(RuntimeError):
    pass