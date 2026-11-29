import json

import pandas as pd

from .diagnostics import DataDiagnostics


class DataContext:
    def __init__(
        self,
        df: pd.DataFrame,
        sample_size: int = 5
    ) -> None:

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if not 0 <= sample_size <= 10:
            raise ValueError(
                "Sample size must be between 0 and 10"
            )

        self.df = df
        self.sample_size = sample_size
        self.diagnostics = DataDiagnostics(self.df)

    def get_schema(self) -> dict:
        return {
            "column_names": self.df.columns.tolist(),
            "data_types": self.df.dtypes.astype(str).to_dict()
        }

    def get_sample(self) -> list:
        sample = self.df.head(self.sample_size)

        return json.loads(
            sample.to_json(
                orient="records",
                date_format="iso"
            )
        )

    def build_context(
        self,
        include_sample: bool = False
    ) -> dict:

        report = self.diagnostics.get_report()

        context = {
            "dataset_schema": self.get_schema(),
            "dataset_shape": {
                "rows": len(self.df),
                "columns": self.df.shape[1]
            },
            "diagnostics": report
        }

        if include_sample:
            context["sample_records"] = self.get_sample()

        return context

    def to_json(
        self,
        include_sample: bool = False
    ) -> str:

        return json.dumps(
            self.build_context(include_sample),
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )