import pandas as pd
import pytest

from src.cleaning.dtypes import convert_column_types


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": ["20", "30", "40"],
        "Salary": ["20000.5", "30000.5", "40000.5"],
        "Date": ["2026-01-01", "2026-02-01", "2026-03-01"],
    })


def test_convert_to_integer(sample_dataframe):
    result = convert_column_types(
        sample_dataframe, {"Age": "int64"}
    )

    assert result["Age"].dtype == "int64"


def test_convert_to_float(sample_dataframe):
    result = convert_column_types(
        sample_dataframe, {"Salary": "float64"}
    )

    assert result["Salary"].dtype == "float64"


def test_convert_to_datetime(sample_dataframe):
    result = convert_column_types(
        sample_dataframe, {"Date": "datetime"}
    )

    assert pd.api.types.is_datetime64_any_dtype(result["Date"])


def test_convert_multiple_columns(sample_dataframe):
    result = convert_column_types(
        sample_dataframe,
        {"Age": "int64", "Salary": "float64"},
    )

    assert result["Age"].dtype == "int64"
    assert result["Salary"].dtype == "float64"


def test_invalid_column_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        convert_column_types(
            sample_dataframe, {"Unknown": "int64"}
        )


def test_invalid_conversion_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        convert_column_types(
            sample_dataframe, {"Date": "int64"}
        )


def test_original_dataframe_is_unchanged(sample_dataframe):
    original = sample_dataframe.copy()

    convert_column_types(sample_dataframe, {"Age": "int64"})

    pd.testing.assert_frame_equal(sample_dataframe, original)