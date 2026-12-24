import pandas as pd
import pytest

from src.cleaning.outliers import handle_outliers


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": [20, 21, 22, 23, 24, 100],
        "Salary": [20000, 21000, 22000, 23000, 24000, 25000],
    })


def test_remove_outliers(sample_dataframe):
    result = handle_outliers(
        sample_dataframe, ["Age"], strategy="remove"
    )

    assert len(result) == 5
    assert 100 not in result["Age"].values


def test_cap_outliers(sample_dataframe):
    result = handle_outliers(
        sample_dataframe, ["Age"], strategy="cap"
    )

    assert result["Age"].max() < 100
    assert len(result) == len(sample_dataframe)


def test_multiple_columns(sample_dataframe):
    result = handle_outliers(
        sample_dataframe,
        ["Age", "Salary"],
        strategy="remove",
    )

    assert len(result) <= len(sample_dataframe)


def test_invalid_strategy_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        handle_outliers(
            sample_dataframe, ["Age"], strategy="invalid"
        )


def test_invalid_factor_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        handle_outliers(
            sample_dataframe, ["Age"], factor=0
        )


def test_non_numeric_column_raises_error():
    dataframe = pd.DataFrame({"City": ["Delhi", "Mumbai"]})

    with pytest.raises(ValueError):
        handle_outliers(dataframe, ["City"])


def test_invalid_column_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        handle_outliers(sample_dataframe, ["Unknown"])


def test_original_dataframe_is_unchanged(sample_dataframe):
    original = sample_dataframe.copy()

    handle_outliers(sample_dataframe, ["Age"])

    pd.testing.assert_frame_equal(sample_dataframe, original)