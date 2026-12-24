from dataclasses import dataclass

import pandas as pd


@dataclass
class Dataset:
    name: str
    dataframe: pd.DataFrame
    source: str = "upload"

    @property
    def rows(self) -> int:
        return len(self.dataframe)

    @property
    def columns(self) -> int:
        return len(self.dataframe.columns)

    @property
    def memory_usage_mb(self) -> float:
        memory_bytes = self.dataframe.memory_usage(
            index=True,
            deep=True,
        ).sum()

        return round(memory_bytes / (1024 ** 2), 2)