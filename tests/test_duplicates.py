import pandas as pd
import pytest

from src.cleaning.duplicates import (
    count_duplicates,
    remove_duplicates,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Name": ["Alice", "Bob", "Alice", "Charlie"],
        "Age": [25, 30, 25, 35],
    })


def test_count_duplicates(sample_dataframe):
    assert count_duplicates(sample_dataframe) == 1


def test_remove_duplicates(sample_dataframe):
    result = remove_duplicates(sample_dataframe)

    assert len(result) == 3
    assert not result.duplicated().any()


def test_keep_last_duplicate(sample_dataframe):
    result = remove_duplicates(sample_dataframe, keep="last")

    assert len(result) == 3


def test_remove_all_duplicate_occurrences(sample_dataframe):
    result = remove_duplicates(sample_dataframe, keep=False)

    assert len(result) == 2


def test_duplicates_using_subset(sample_dataframe):
    assert count_duplicates(
        sample_dataframe, subset=["Name"]
    ) == 1


def test_invalid_subset_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        remove_duplicates(
            sample_dataframe, subset=["Unknown"]
        )


def test_original_dataframe_is_unchanged(sample_dataframe):
    original = sample_dataframe.copy()

    remove_duplicates(sample_dataframe)

    pd.testing.assert_frame_equal(sample_dataframe, original)