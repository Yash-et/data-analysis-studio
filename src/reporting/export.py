from io import BytesIO

import pandas as pd
import plotly.graph_objects as go


def generate_analysis_summary(dataframe: pd.DataFrame) -> dict:
    """Generate a concise summary of a dataframe."""
    return {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "missing_cells": int(dataframe.isna().sum().sum()),
        "duplicate_rows": int(dataframe.duplicated().sum()),
        "numeric_columns": len(dataframe.select_dtypes(include="number").columns),
        "categorical_columns": len(dataframe.select_dtypes(include=["object", "str", "category"]).columns),
    }


def export_dataframe(
    dataframe: pd.DataFrame,
    file_format: str = "csv",
) -> bytes:
    """Export a dataframe into the requested file format."""
    file_format = file_format.lower()

    if file_format == "csv":
        return dataframe.to_csv(index=False).encode("utf-8")

    if file_format == "xlsx":
        buffer = BytesIO()
        dataframe.to_excel(buffer, index=False, engine="openpyxl")
        return buffer.getvalue()

    if file_format == "json":
        return dataframe.to_json(orient="records", indent=2).encode("utf-8")

    if file_format == "parquet":
        buffer = BytesIO()
        dataframe.to_parquet(buffer, index=False)
        return buffer.getvalue()

    raise ValueError(f"Unsupported export format: {file_format}")


def export_chart(figure: go.Figure) -> bytes:
    """Export a Plotly chart as an HTML file."""
    html = figure.to_html(
        full_html=True,
        include_plotlyjs="cdn",
    )
    return html.encode("utf-8")


def generate_analysis_report(
    dataframe: pd.DataFrame,
    dataset_name: str = "Dataset",
) -> str:
    """Generate a Markdown analysis report."""
    summary = generate_analysis_summary(dataframe)
    descriptive_stats = (
        dataframe.describe(include="all")
        .astype("string")
        .fillna("-")
    )

    report = [
        f"# Analysis Report: {dataset_name}",
        "",
        "## Dataset Overview",
        f"- Rows: {summary['rows']}",
        f"- Columns: {summary['columns']}",
        f"- Missing cells: {summary['missing_cells']}",
        f"- Duplicate rows: {summary['duplicate_rows']}",
        f"- Numeric columns: {summary['numeric_columns']}",
        f"- Categorical columns: {summary['categorical_columns']}",
        "",
        "## Descriptive Statistics",
        "```text",
        descriptive_stats.to_string(),
        "```",
    ]

    return "\n".join(report)