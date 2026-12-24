import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.core.constants import DEFAULT_CHART_HEIGHT


def create_histogram(
    dataframe: pd.DataFrame,
    column: str,
    color: str | None = None,
    bins: int = 30,
) -> go.Figure:
    """Create a histogram for a numeric column."""
    if column not in dataframe.columns:
        raise ValueError(f"Unknown column: {column}")

    if not pd.api.types.is_numeric_dtype(dataframe[column]):
        raise ValueError("Histogram requires a numeric column.")

    if bins < 1:
        raise ValueError("Bins must be greater than zero.")

    fig = px.histogram(
        dataframe,
        x=column,
        color=color,
        nbins=bins,
        title=f"Histogram of {column}",
    )
    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig


def create_box_plot(
    dataframe: pd.DataFrame,
    column: str,
    group_by: str | None = None,
) -> go.Figure:
    """Create a box plot for a numeric column."""
    if column not in dataframe.columns:
        raise ValueError(f"Unknown column: {column}")

    if not pd.api.types.is_numeric_dtype(dataframe[column]):
        raise ValueError("Box plot requires a numeric column.")

    if group_by is not None and group_by not in dataframe.columns:
        raise ValueError(f"Unknown grouping column: {group_by}")

    fig = px.box(
        dataframe,
        x=group_by,
        y=column,
        title=f"Box Plot of {column}",
    )
    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig


def create_bar_chart(
    dataframe: pd.DataFrame,
    x: str,
    y: str | None = None,
    color: str | None = None,
) -> go.Figure:
    """Create a bar chart."""
    for column in [x, y, color]:
        if column is not None and column not in dataframe.columns:
            raise ValueError(f"Unknown column: {column}")

    if y is None:
        fig = px.histogram(
            dataframe,
            x=x,
            color=color,
            title=f"Count by {x}",
        )
        fig.update_layout(barmode="group")
    else:
        fig = px.bar(
            dataframe,
            x=x,
            y=y,
            color=color,
            title=f"{y} by {x}",
        )

    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig


def create_line_chart(
    dataframe: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
) -> go.Figure:
    """Create a line chart."""
    for column in [x, y, color]:
        if column is not None and column not in dataframe.columns:
            raise ValueError(f"Unknown column: {column}")

    if not pd.api.types.is_numeric_dtype(dataframe[y]):
        raise ValueError("Line chart requires a numeric Y column.")

    fig = px.line(
        dataframe,
        x=x,
        y=y,
        color=color,
        title=f"{y} over {x}",
    )
    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig


def create_scatter_plot(
    dataframe: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    size: str | None = None,
) -> go.Figure:
    """Create a scatter plot."""
    for column in [x, y, color, size]:
        if column is not None and column not in dataframe.columns:
            raise ValueError(f"Unknown column: {column}")

    for column in [x, y]:
        if not pd.api.types.is_numeric_dtype(dataframe[column]):
            raise ValueError(
                "Scatter plot requires numeric X and Y columns."
            )

    fig = px.scatter(
        dataframe,
        x=x,
        y=y,
        color=color,
        size=size,
        title=f"{y} vs {x}",
    )
    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig


def create_correlation_heatmap(
    dataframe: pd.DataFrame,
    columns: list[str] | None = None,
) -> go.Figure:
    """Create a correlation heatmap for numeric columns."""
    selected = (
        dataframe[columns]
        if columns is not None
        else dataframe.select_dtypes(include="number")
    )

    if columns is not None:
        invalid = [
            column for column in columns
            if column not in dataframe.columns
        ]

        if invalid:
            raise ValueError(f"Unknown columns: {invalid}")

        non_numeric = [
            column for column in columns
            if not pd.api.types.is_numeric_dtype(dataframe[column])
        ]

        if non_numeric:
            raise ValueError(
                f"Correlation requires numeric columns: {non_numeric}"
            )

    if selected.shape[1] < 2:
        raise ValueError(
            "At least two numeric columns are required."
        )

    correlation = selected.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap",
    )
    fig.update_layout(height=DEFAULT_CHART_HEIGHT)

    return fig
