import pandas as pd

from src.core.dataset import Dataset


def test_dataset_metadata():
    dataframe = pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
        }
    )

    dataset = Dataset(
        name="people.csv",
        dataframe=dataframe,
    )

    assert dataset.name == "people.csv"
    assert dataset.rows == 3
    assert dataset.columns == 2
    assert dataset.source == "upload"


def test_dataset_memory_usage():
    dataframe = pd.DataFrame(
        {"value": [10, 20, 30]}
    )

    dataset = Dataset(
        name="sample.csv",
        dataframe=dataframe,
    )

    assert dataset.memory_usage_mb >= 0