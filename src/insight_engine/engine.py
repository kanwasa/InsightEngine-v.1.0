from pathlib import Path

import pandas as pd

from .session import Sessiondata
from .config import LLMConfig

from .data.diagnostics import DataDiagnostics
from .data.context import DataContext

from .analysis.ollama_client import OllamaClient
from .analysis.schemas import ExecutionPlan
from .analysis.executor import ExecutionEngine

from .analysis.query_planner import QueryPlanner
from .analysis.query_executor import QueryExecutor

from .ml.base import MLConfig, TaskType, ModelName
from .ml.training import train_model
from .ml.registry import ModelRegistry
from .ml.inference import predict


class InsightEngine:

    def __init__(
        self,
        filepath: str | Path,
        llm_config: LLMConfig | None = None,
        registry_path: str | Path = "models"
    ) -> None:

        self._session = Sessiondata(filepath)

        self._llm_config = llm_config or LLMConfig()

        self._executor = ExecutionEngine(
            self._session
        )

        self._query_executor = QueryExecutor(
            self._session
        )

        self._registry_path = Path(registry_path)

        self._registry = None

        self._llm = None

        self._query_planner = None


    # -------------------------------
    # Dataset management
    # -------------------------------

    def get_data(
        self,
        raw: bool = False
    ) -> pd.DataFrame:

        if raw:
            return self._session.get_raw_df()

        return self._session.get_working_df()


    def reset(self) -> None:

        self._session.reset()


    def diagnose(
        self,
        raw: bool = False
    ) -> dict:

        df = self.get_data(raw=raw)

        return DataDiagnostics(df).get_report()


    def get_context(
        self,
        include_sample: bool = False
    ) -> dict:

        df = self.get_data()

        return DataContext(df).build_context(
            include_sample=include_sample
        )


    # -------------------------------
    # AI preprocessing
    # -------------------------------

    def generate_plan(
        self,
        request: str,
        include_sample: bool = False
    ) -> ExecutionPlan:

        if self._llm is None:

            self._llm = OllamaClient(
                self._llm_config
            )

        context = self.get_context(
            include_sample=include_sample
        )

        return self._llm.generate_plan(
            request,
            context
        )


    def preview(
        self,
        plan: ExecutionPlan
    ) -> dict:

        return self._executor.preview(plan)


    def execute(
        self,
        plan: ExecutionPlan,
        approved: bool = False
    ) -> dict:

        return self._executor.execute(
            plan,
            approved=approved
        )


    def get_history(self) -> list:

        return self._executor.get_history()


    # -------------------------------
    # Natural language analytics
    # -------------------------------

    def analyze(
        self,
        request: str,
        include_sample: bool = False
    ) -> dict:

        if self._query_planner is None:

            self._query_planner = QueryPlanner(
                self._llm_config
            )

        context = self.get_context(
            include_sample=include_sample
        )

        query = self._query_planner.generate_query(
            request,
            context
        )

        result = self._query_executor.execute(
            query
        )

        return {
            "query": query.model_dump(),
            "result": result
        }


    # -------------------------------
    # Machine learning
    # -------------------------------

    def train(
        self,
        target: str,
        task: TaskType,
        model: ModelName = "random_forest",
        test_size: float = 0.2,
        random_state: int = 42,
        scale_numeric: bool = True,
        use_raw_data: bool = True
    ) -> dict:

        config = MLConfig(
            target=target,
            task=task,
            model=model,
            test_size=test_size,
            random_state=random_state,
            scale_numeric=scale_numeric
        )

        df = self.get_data(
            raw=use_raw_data
        )

        return train_model(
            df,
            config
        )


    # -------------------------------
    # Model registry
    # -------------------------------

    def _get_registry(self) -> ModelRegistry:

        if self._registry is None:

            self._registry = ModelRegistry(
                self._registry_path
            )

        return self._registry


    def save_model(
        self,
        model_name: str,
        training_result: dict
    ) -> dict:

        return self._get_registry().save(
            model_name,
            training_result
        )


    def list_models(self) -> list[str]:

        return self._get_registry().list_models()


    def get_model_metadata(
        self,
        model_name: str
    ) -> dict:

        return self._get_registry().get_metadata(
            model_name
        )


    def load_model(
        self,
        model_name: str,
        *,
        trusted: bool = False
    ) -> dict:

        return self._get_registry().load(
            model_name,
            trusted=trusted
        )


    # -------------------------------
    # Model inference
    # -------------------------------

    def predict(
        self,
        model_name: str,
        df: pd.DataFrame | None = None,
        *,
        trusted: bool = False,
        allow_extra_columns: bool = False
    ) -> dict:

        saved_model = self.load_model(
            model_name,
            trusted=trusted
        )

        if df is None:

            df = self.get_data(raw=True)

        return predict(
            saved_model,
            df,
            allow_extra_columns=allow_extra_columns
        )