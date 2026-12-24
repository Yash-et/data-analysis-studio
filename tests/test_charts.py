import pandas as pd
import plotly.graph_objects as go
import pytest

from src.visualization.charts import (
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_line_chart,
    create_scatter_plot,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Age": [20, 25, 30, 35, 40],
        "Salary": [20000, 25000, 30000, 35000, 40000],
        "City": ["Delhi", "Mumbai", "Delhi", "Pune", "Mumbai"],
        "Date": pd.date_range("2026-01-01", periods=5),
    })


def test_create_histogram(sample_dataframe):
    fig = create_histogram(sample_dataframe, "Age")

    assert isinstance(fig, go.Figure)


def test_create_box_plot(sample_dataframe):
    fig = create_box_plot(sample_dataframe, "Salary")

    assert isinstance(fig, go.Figure)


def test_create_bar_chart(sample_dataframe):
    fig = create_bar_chart(sample_dataframe, x="City")

    assert isinstance(fig, go.Figure)


def test_create_value_bar_chart(sample_dataframe):
    fig = create_bar_chart(
        sample_dataframe, x="Age", y="Salary"
    )

    assert isinstance(fig, go.Figure)


def test_create_line_chart(sample_dataframe):
    fig = create_line_chart(
        sample_dataframe, x="Date", y="Salary"
    )

    assert isinstance(fig, go.Figure)


def test_create_scatter_plot(sample_dataframe):
    fig = create_scatter_plot(
        sample_dataframe, x="Age", y="Salary"
    )

    assert isinstance(fig, go.Figure)


def test_create_correlation_heatmap(sample_dataframe):
    fig = create_correlation_heatmap(sample_dataframe)

    assert isinstance(fig, go.Figure)


def test_histogram_rejects_non_numeric_column(sample_dataframe):
    with pytest.raises(ValueError):
        create_histogram(sample_dataframe, "City")


def test_box_plot_rejects_unknown_column(sample_dataframe):
    with pytest.raises(ValueError):
        create_box_plot(sample_dataframe, "Unknown")


def test_line_chart_rejects_non_numeric_y(sample_dataframe):
    with pytest.raises(ValueError):
        create_line_chart(
            sample_dataframe, x="Date", y="City"
        )


def test_scatter_rejects_non_numeric_x(sample_dataframe):
    with pytest.raises(ValueError):
        create_scatter_plot(
            sample_dataframe, x="City", y="Salary"
        )


def test_heatmap_requires_two_numeric_columns():
    dataframe = pd.DataFrame({"Age": [20, 30, 40]})

    with pytest.raises(ValueError):
        create_correlation_heatmap(dataframe)


def test_invalid_bins_raise_error(sample_dataframe):
    with pytest.raises(ValueError):
        create_histogram(sample_dataframe, "Age", bins=0)
