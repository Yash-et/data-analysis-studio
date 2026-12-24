import pandas as pd
import plotly.express as px
import pytest

from src.reporting.export import (
    export_chart,
    export_dataframe,
    generate_analysis_report,
    generate_analysis_summary,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "score": [85.5, 90.0, 95.5],
        }
    )


def test_generate_analysis_summary(sample_dataframe):
    summary = generate_analysis_summary(sample_dataframe)

    assert summary["rows"] == 3
    assert summary["columns"] == 3
    assert summary["missing_cells"] == 0
    assert summary["duplicate_rows"] == 0
    assert summary["numeric_columns"] == 2
    assert summary["categorical_columns"] == 1


def test_export_dataframe_csv(sample_dataframe):
    result = export_dataframe(sample_dataframe, "csv")

    assert isinstance(result, bytes)
    assert b"name,age,score" in result


def test_export_dataframe_excel(sample_dataframe):
    result = export_dataframe(sample_dataframe, "xlsx")

    assert isinstance(result, bytes)
    assert len(result) > 0


def test_export_dataframe_json(sample_dataframe):
    result = export_dataframe(sample_dataframe, "json")

    assert isinstance(result, bytes)
    assert b"Alice" in result


def test_export_dataframe_parquet(sample_dataframe):
    result = export_dataframe(sample_dataframe, "parquet")

    assert isinstance(result, bytes)
    assert len(result) > 0


def test_export_dataframe_unsupported_format(sample_dataframe):
    with pytest.raises(ValueError, match="Unsupported export format"):
        export_dataframe(sample_dataframe, "pdf")


def test_export_chart():
    figure = px.histogram(x=[1, 2, 3])
    result = export_chart(figure)

    assert isinstance(result, bytes)
    assert b"<html" in result


def test_generate_analysis_report(sample_dataframe):
    report = generate_analysis_report(sample_dataframe, "Test Data")

    assert "# Analysis Report: Test Data" in report
    assert "## Dataset Overview" in report
    assert "## Descriptive Statistics" in report
    assert "Rows: 3" in report