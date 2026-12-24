import pandas as pd
import pytest

from src.cleaning.columns import drop_columns, rename_columns


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Name": ["Alice", "Bob"],
        "Age": [25, 30],
        "City": ["Delhi", "Mumbai"],
    })


def test_drop_columns(sample_dataframe):
    result = drop_columns(sample_dataframe, ["City"])

    assert list(result.columns) == ["Name", "Age"]


def test_drop_multiple_columns(sample_dataframe):
    result = drop_columns(sample_dataframe, ["Age", "City"])

    assert list(result.columns) == ["Name"]


def test_rename_columns(sample_dataframe):
    result = rename_columns(sample_dataframe, {"Name": "Full Name"})

    assert "Full Name" in result.columns
    assert "Name" not in result.columns


def test_rename_multiple_columns(sample_dataframe):
    result = rename_columns(
        sample_dataframe,
        {"Name": "Full Name", "Age": "Years"},
    )

    assert list(result.columns) == ["Full Name", "Years", "City"]


def test_invalid_column_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        drop_columns(sample_dataframe, ["Salary"])


def test_empty_column_name_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        rename_columns(sample_dataframe, {"Name": "  "})


def test_duplicate_column_name_raises_error(sample_dataframe):
    with pytest.raises(ValueError):
        rename_columns(sample_dataframe, {"Age": "Name"})


def test_original_dataframe_is_unchanged(sample_dataframe):
    original = sample_dataframe.copy()

    drop_columns(sample_dataframe, ["City"])
    rename_columns(sample_dataframe, {"Name": "Full Name"})

    pd.testing.assert_frame_equal(sample_dataframe, original)