from pathlib import Path
import pandas as pd


class DataLoader:

    def __init__(self, file_path: str | Path) :
        self.file_path = Path(file_path)

    def validate(self) -> None:

        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"File not found: {self.file_path}"
            )


        if self.file_path.suffix.lower() != ".csv":
            raise ValueError("Unsupported file format")


    def load(self) -> pd.DataFrame:
        self.validate()

        return pd.read_csv(self.file_path)