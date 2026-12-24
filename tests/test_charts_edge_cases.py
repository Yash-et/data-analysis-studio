
import pandas as pd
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
    })


def test_histogram_with_color(sample_dataframe):
    fig = create_histogram(
        sample_dataframe, "Age", color="City"
    )

    assert fig is not None


def test_box_plot_with_grouping(sample_dataframe):
    fig = create_box_plot(
        sample_dataframe, "Salary", group_by="City"
    )

    assert fig is not None


def test_bar_chart_with_color(sample_dataframe):
    fig = create_bar_chart(
        sample_dataframe, x="City", color="City"
    )

    assert fig is not None


def test_line_chart_with_color(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe["Group"] = ["A", "A", "B", "B", "B"]

    fig = create_line_chart(
        dataframe, x="Age", y="Salary", color="Group"
    )

    assert fig is not None


def test_scatter_with_color_and_size(sample_dataframe):
    dataframe = sample_dataframe.copy()
    dataframe["Group"] = ["A", "A", "B", "B", "B"]

    fig = create_scatter_plot(
        dataframe,
        x="Age",
        y="Salary",
        color="Group",
        size="Salary",
    )

    assert fig is not None


def test_heatmap_with_selected_columns(sample_dataframe):
    fig = create_correlation_heatmap(
        sample_dataframe,
        columns=["Age", "Salary"],
    )

    assert fig is not None


def test_heatmap_rejects_non_numeric_selected_column(
    sample_dataframe,
):
    with pytest.raises(ValueError):
        create_correlation_heatmap(
            sample_dataframe,
            columns=["Age", "City"],
        )


def test_histogram_rejects_unknown_color(sample_dataframe):
    with pytest.raises(ValueError):
        create_histogram(
            sample_dataframe, "Age", color="Unknown"
        )


def test_scatter_rejects_unknown_size(sample_dataframe):
    with pytest.raises(ValueError):
        create_scatter_plot(
            sample_dataframe,
            x="Age",
            y="Salary",
            size="Unknown",
        )


def test_box_plot_rejects_unknown_grouping(sample_dataframe):
    with pytest.raises(ValueError):
        create_box_plot(
            sample_dataframe,
            "Salary",
            group_by="Unknown",
        )
