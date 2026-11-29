import pandas as pd
import json


class DataDiagnostics:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df

    def get_overview(self) -> dict:
        return {
            "rows": len(self.df),
            "columns": self.df.shape[1],
            "column_names": self.df.columns.tolist(),
            "data_types": self.df.dtypes.astype(str).to_dict()
        }

    def get_missing_values(self) -> dict:
        missing_count = self.df.isna().sum()
        total_rows = len(self.df)
        result = {}

        for col in self.df.columns:
            count = int(missing_count[col])

            result[col] = {
                "missing_count": count,
                "missing_percentage": round(
                    (count / total_rows) * 100, 2
                ) if total_rows > 0 else 0.0,
                "has_missing": bool(count)
            }

        return result

    def get_duplicates(self) -> dict:
        total_rows = len(self.df)
        count = int(self.df.duplicated().sum())

        return {
            "duplicate_count": count,
            "duplicate_percentage": round(
                (count / total_rows) * 100, 2
            ) if total_rows > 0 else 0.0,
            "has_duplicates": bool(count),
            "unique_rows": total_rows - count
        }

    def get_unique_values(self) -> dict:
        unique_counts = self.df.nunique(dropna=True)
        total_rows = len(self.df)
        result = {}

        for col in self.df.columns:
            count = int(unique_counts[col])

            result[col] = {
                "unique_count": count,
                "unique_percentage": round(
                    (count / total_rows) * 100, 2
                ) if total_rows > 0 else 0.0,
                "is_constant": count == 1,
                "is_all_unique": total_rows > 0 and count == total_rows
            }

        return result

    def get_numeric_statistics(self) -> dict:
        numeric_df = self.df.select_dtypes(include="number")

        if numeric_df.empty:
            return {}

        stats = numeric_df.describe().round(4)

        return json.loads(stats.to_json())

    def get_categorical_statistics(self) -> dict:
        categorical_df = self.df.select_dtypes(
            include=["object", "category", "string", "bool"]
        )

        result = {}

        for col in categorical_df.columns:
            counts = categorical_df[col].value_counts(
                dropna=True
            )

            result[col] = {
                "unique_count": int(
                    categorical_df[col].nunique()
                ),
                "most_frequent": (
                    str(counts.index[0])
                    if not counts.empty else None
                ),
                "frequency": (
                    int(counts.iloc[0])
                    if not counts.empty else 0
                ),
                "top_values": {
                    str(value): int(count)
                    for value, count in counts.head(5).items()
                }
            }

        return result

    def get_memory_usage(self) -> dict:
        memory = self.df.memory_usage(
            index=True,
            deep=True
        )

        total_bytes = int(memory.sum())

        return {
            "total_bytes": total_bytes,
            "total_kb": round(total_bytes / 1024, 4),
            "total_mb": round(total_bytes / (1024 ** 2), 4)
        }

    def get_report(self) -> dict:
        return {
            "overview": self.get_overview(),
            "missing_values": self.get_missing_values(),
            "duplicates": self.get_duplicates(),
            "unique_values": self.get_unique_values(),
            "numeric_statistics": self.get_numeric_statistics(),
            "categorical_statistics": self.get_categorical_statistics(),
            "memory_usage": self.get_memory_usage()
        }