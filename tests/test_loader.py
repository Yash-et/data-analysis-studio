from io import BytesIO, StringIO

import pandas as pd
import pytest

from src.data.loader import load_dataframe, validate_file


def test_validate_supported_file():
    for filename in [
        "sample.csv",
        "sample.xlsx",
        "sample.json",
        "sample.parquet",
    ]:
        validate_file(filename)

def test_validate_unsupported_file():
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_file("sample.txt")

def test_load_csv():
    file = StringIO("name,age\nAlice,25\nBob,30")
    file.name = "sample.csv"

    dataframe = load_dataframe(file)

    assert dataframe.shape == (2, 2)
    assert list(dataframe.columns) == ["name", "age"]

def test_load_json():
    content = b'[{"name": "Alice", "age": 25}]'
    file = BytesIO(content)
    file.name = "sample.json"

    dataframe = load_dataframe(file)

    assert dataframe.shape == (1, 2)
    assert dataframe.iloc[0]["name"] == "Alice"

def test_load_excel():
    buffer = BytesIO()

    pd.DataFrame(
        {"name": ["Alice"], "age": [25]}
    ).to_excel(buffer, index=False)

    buffer.seek(0)
    buffer.name = "sample.xlsx"

    dataframe = load_dataframe(buffer)

    assert dataframe.shape == (1, 2)
    assert dataframe.iloc[0]["name"] == "Alice"

def test_load_parquet():
    buffer = BytesIO()

    pd.DataFrame(
        {"name": ["Alice"], "age": [25]}
    ).to_parquet(buffer, index=False)

    buffer.seek(0)
    buffer.name = "sample.parquet"

    dataframe = load_dataframe(buffer)

    assert dataframe.shape == (1, 2)
    assert dataframe.iloc[0]["name"] == "Alice"
