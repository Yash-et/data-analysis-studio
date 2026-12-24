
import pandas as pd

from src.analysis.exploration import (
    column_information,
    dataset_overview,
    descriptive_statistics,
    duplicate_count,
    missing_value_analysis,
    unique_value_counts,
)


def test_empty_dataframe():
    df = pd.DataFrame()

    overview = dataset_overview(df)

    assert overview["rows"] == 0
    assert overview["columns"] == 0
    assert overview["duplicate_rows"] == 0


def test_all_null_column():
    df = pd.DataFrame(
        {
            "value": [None, None, None],
        }
    )

    missing = missing_value_analysis(df)

    assert missing.loc["value", "Missing Values"] == 3
    assert missing.loc["value", "Missing Percentage"] == 100


def test_mixed_data_types():
    df = pd.DataFrame(
        {
            "mixed": [10, "hello", 20, None],
        }
    )

    stats = descriptive_statistics(df)

    assert "mixed" in stats.index


def test_duplicate_count_without_duplicates():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
        }
    )

    assert duplicate_count(df) == 0


def test_unique_counts_with_null_values():
    df = pd.DataFrame(
        {
            "value": [1, 1, 2, None],
        }
    )

    result = unique_value_counts(df)

    assert result.loc[0, "Unique Values"] == 2


def test_column_information_empty_dataframe():
    df = pd.DataFrame()

    result = column_information(df)

    assert list(result.columns) == [
        "Column",
        "Data Type",
        "Non-Null Count",
        "Missing Count",
    ]
    assert result.empty
