import pandas as pd
import pytest

from src.cleaning.missing_values import handle_missing_values


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": [20, None, 40, 30],
        "Salary": [20000, 30000, None, 40000],
        "City": ["Delhi", None, "Mumbai", "Delhi"],
    })


def test_drop_missing_rows(sample_dataframe):
    result = handle_missing_values(sample_dataframe, "drop")

    assert len(result) == 2
    assert result.isna().sum().sum() == 0


def test_fill_with_mean(sample_dataframe):
    result = handle_missing_values(
        sample_dataframe, "mean", columns=["Age"]
    )

    assert result["Age"].isna().sum() == 0
    assert result["Age"].iloc[1] == 30


def test_fill_with_median(sample_dataframe):
    result = handle_missing_values(
        sample_dataframe, "median", columns=["Age"]
    )

    assert result["Age"].iloc[1] == 30


def test_fill_with_mode(sample_dataframe):
    result = handle_missing_values(
        sample_dataframe, "mode", columns=["City"]
    )

    assert result["City"].iloc[1] == "Delhi"


def test_fill_with_constant(sample_dataframe):
    result = handle_missing_values(
        sample_dataframe,
        "constant",
        columns=["City"],
        fill_value="Unknown",
    )

    assert result["City"].iloc[1] == "Unknown"


def test_original_dataframe_is_unchanged(sample_dataframe):
    original = sample_dataframe.copy()

    handle_missing_values(
        sample_dataframe, "mean", columns=["Age"]
    )

    pd.testing.assert_frame_equal(sample_dataframe, original)


def test_invalid_strategy_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        handle_missing_values(sample_dataframe, "invalid")