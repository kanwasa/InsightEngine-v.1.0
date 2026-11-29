from insight_engine.data.loader import DataLoader
from pathlib import Path
import pandas as pd

class Sessiondata:
    def __init__(self,filepath : str | Path) -> None:
        self.filepath = Path(filepath)
        self.loader = DataLoader(Path(filepath))
        self._raw_df = self.loader.load()
        self._working_df = self._raw_df.copy()

    def get_raw_df(self) -> pd.DataFrame:
        return self._raw_df.copy()

    def get_working_df(self) -> pd.DataFrame:
        return self._working_df.copy()

    def reset(self) -> None:
        self._working_df = self._raw_df.copy()


    def update_working_df(self, df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        self._working_df = df.copy()