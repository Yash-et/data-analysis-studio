import pandas as pd
import pytest

from src.analysis.exploration import (
    column_information,
    dataset_overview,
    descriptive_statistics,
    duplicate_count,
    missing_value_analysis,
    unique_value_counts,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Alice", None],
            "age": [25, 30, 25, 40],
            "salary": [50000, 60000, 50000, None],
        }
    )


def test_dataset_overview(sample_dataframe):
    overview = dataset_overview(sample_dataframe)

    assert overview["rows"] == 4
    assert overview["columns"] == 3
    assert overview["duplicate_rows"] == 1
    assert overview["memory_usage_mb"] >= 0


def test_column_information(sample_dataframe):
    info = column_information(sample_dataframe)

    assert list(info["Column"]) == ["name", "age", "salary"]
    assert list(info["Missing Count"]) == [1, 0, 1]


def test_missing_value_analysis(sample_dataframe):
    result = missing_value_analysis(sample_dataframe)

    assert result.loc["name", "Missing Values"] == 1
    assert result.loc["salary", "Missing Values"] == 1
    assert result.loc["age", "Missing Percentage"] == 0


def test_duplicate_count(sample_dataframe):
    assert duplicate_count(sample_dataframe) == 1


def test_unique_value_counts(sample_dataframe):
    result = unique_value_counts(sample_dataframe)

    assert list(result["Unique Values"]) == [2, 3, 2]


def test_descriptive_statistics(sample_dataframe):
    result = descriptive_statistics(sample_dataframe)

    assert "mean" in result.columns
    assert "count" in result.columns
    assert "age" in result.index


def test_exploration_does_not_modify_dataframe(sample_dataframe):
    original = sample_dataframe.copy(deep=True)

    dataset_overview(sample_dataframe)
    missing_value_analysis(sample_dataframe)
    descriptive_statistics(sample_dataframe)

    pd.testing.assert_frame_equal(sample_dataframe, original)