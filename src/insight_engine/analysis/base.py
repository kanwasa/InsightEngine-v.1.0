from abc import ABC, abstractmethod

from .schemas import ExecutionPlan


class LLMError(RuntimeError):
    pass


class BaseLLM(ABC):

    @abstractmethod
    def generate_plan(
        self,
        user_request: str,
        dataset_context: dict
    ) -> ExecutionPlan:
        pass