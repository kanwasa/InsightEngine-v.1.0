from abc import ABC, abstractmethod

import pandas as pd

from ..analysis.schemas import ExecutionPlan


class GuardrailError(ValueError):
    pass


class BaseGuardrail(ABC):

    @abstractmethod
    def validate(
        self,
        plan: ExecutionPlan,
        df: pd.DataFrame
    ) -> None:
        pass