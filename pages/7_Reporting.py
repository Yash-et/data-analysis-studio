
import streamlit as st

from src.core.session import get_active_dataset
from src.reporting.export import (
    export_chart,
    export_dataframe,
    generate_analysis_report,
    generate_analysis_summary,
)
from src.visualization.charts import create_histogram

st.set_page_config(page_title="Reporting & Export", page_icon="📄", layout="wide")

st.title("Reporting & Export")
st.caption("Export datasets, charts, and analysis reports.")

dataset = get_active_dataset()

if dataset is None:
    st.info("Import a dataset first to use reporting and export features.")
    st.stop()

dataframe = dataset.dataframe

st.header("Dataset Summary")

summary = generate_analysis_summary(dataframe)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", summary["rows"])
col2.metric("Columns", summary["columns"])
col3.metric("Missing Cells", summary["missing_cells"])
col4.metric("Duplicate Rows", summary["duplicate_rows"])

st.divider()

st.header("Export Dataset")

export_format = st.selectbox(
    "Choose export format",
    ["csv", "xlsx", "json", "parquet"],
)

file_data = export_dataframe(dataframe, export_format)

st.download_button(
    "Download Dataset",
    data=file_data,
    file_name=f"{dataset.name}.{export_format}",
    mime={
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "json": "application/json",
        "parquet": "application/octet-stream",
    }[export_format],
)

st.divider()

st.header("Export Chart")

numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()

if numeric_columns:
    selected_column = st.selectbox(
        "Select a numeric column",
        numeric_columns,
    )

    figure = create_histogram(dataframe, selected_column)
    st.plotly_chart(figure, use_container_width=True)

    chart_data = export_chart(figure)

    st.download_button(
        "Download Chart (HTML)",
        data=chart_data,
        file_name=f"{selected_column}_histogram.html",
        mime="text/html",
    )
else:
    st.info("No numeric columns available for chart export.")

st.divider()

st.header("Generate Analysis Report")

report = generate_analysis_report(dataframe, dataset.name)

with st.expander("Preview Report"):
    st.markdown(report)

st.download_button(
    "Download Analysis Report",
    data=report.encode("utf-8"),
    file_name=f"{dataset.name}_analysis_report.md",
    mime="text/markdown",
)
