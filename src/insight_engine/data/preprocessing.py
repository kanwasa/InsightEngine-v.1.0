import pandas as pd


class DataPreprocessor:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    def _validate_column(self, column: str) -> None:
        if column not in self.df.columns:
            raise ValueError(f"Column not found: {column}")

    def drop_duplicates(self) -> None:
        self.df = self.df.drop_duplicates()

    def drop_missing(self, column: str) -> None:
        self._validate_column(column)
        self.df = self.df.dropna(subset=[column])

    def fill_missing(
        self,
        column: str,
        strategy: str,
        value=None
    ) -> None:

        self._validate_column(column)

        series = self.df[column]

        if strategy in ("mean", "median"):
            if not pd.api.types.is_numeric_dtype(series):
                raise ValueError(
                    f"{strategy} requires a numeric column"
                )

        if strategy == "mean":
            fill_value = series.mean()

        elif strategy == "median":
            fill_value = series.median()

        elif strategy == "mode":
            modes = series.mode()

            if modes.empty:
                raise ValueError("No mode available")

            fill_value = modes.iloc[0]

        elif strategy == "constant":
            fill_value = value

        else:
            raise ValueError(
                f"Unsupported strategy: {strategy}"
            )

        if pd.isna(fill_value):
            raise ValueError("Invalid fill value")

        self.df[column] = series.fillna(fill_value)

    def drop_column(self, column: str) -> None:
        self._validate_column(column)
        self.df = self.df.drop(columns=[column])

    def rename_column(
        self,
        column: str,
        new_name: str
    ) -> None:

        self._validate_column(column)

        if new_name in self.df.columns:
            raise ValueError(
                f"Column already exists: {new_name}"
            )

        self.df = self.df.rename(
            columns={column: new_name}
        )

    def convert_dtype(
        self,
        column: str,
        dtype: str
    ) -> None:

        self._validate_column(column)

        allowed_types = {
            "int64",
            "Int64",
            "float64",
            "string",
            "category"
        }

        if dtype not in allowed_types:
            raise ValueError(
                f"Unsupported data type: {dtype}"
            )

        self.df[column] = self.df[column].astype(dtype)

    def get_dataframe(self) -> pd.DataFrame:
        return self.df.copy()