
import streamlit as st

from src.core.session import (
    get_active_dataset,
    initialize_session,
)
from src.visualization.charts import (
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_line_chart,
    create_scatter_plot,
)

st.set_page_config(
    page_title="Data Visualization",
    page_icon="📊",
    layout="wide",
)

initialize_session()

st.title("Data Visualization")
st.caption("Create interactive charts from your active dataset.")

dataset = get_active_dataset()

if dataset is None:
    st.info("Import a dataset first to create visualizations.")
    st.stop()

dataframe = dataset.dataframe

st.subheader(f"Dataset: {dataset.name}")
st.caption(f"{dataset.rows:,} rows · {dataset.columns} columns")

chart_type = st.selectbox(
    "Chart Type",
    [
        "Histogram",
        "Box Plot",
        "Bar Chart",
        "Line Chart",
        "Scatter Plot",
        "Correlation Heatmap",
    ],
)

all_columns = dataframe.columns.tolist()
numeric_columns = dataframe.select_dtypes(
    include="number"
).columns.tolist()

fig = None

try:
    if chart_type == "Histogram":
        column = st.selectbox("Column", all_columns)
        bins = st.slider("Number of bins", 5, 100, 30)

        fig = create_histogram(
            dataframe,
            column=column,
            bins=bins,
        )

    elif chart_type == "Box Plot":
        column = st.selectbox("Numeric column", numeric_columns)

        group_by = st.selectbox(
            "Group by (optional)",
            [None] + [
                col for col in all_columns if col != column
            ],
            format_func=lambda value: value or "None",
        )

        fig = create_box_plot(
            dataframe,
            column=column,
            group_by=group_by,
        )

    elif chart_type == "Bar Chart":
        x = st.selectbox("Category / X column", all_columns)

        y = st.selectbox(
            "Value / Y column (optional)",
            [None] + numeric_columns,
            format_func=lambda value: value or "Count",
        )

        fig = create_bar_chart(
            dataframe,
            x=x,
            y=y,
        )

    elif chart_type == "Line Chart":
        x = st.selectbox("X column", all_columns)
        y = st.selectbox("Y column", numeric_columns)

        fig = create_line_chart(
            dataframe,
            x=x,
            y=y,
        )

    elif chart_type == "Scatter Plot":
        x = st.selectbox("X column", numeric_columns)
        y = st.selectbox(
            "Y column",
            numeric_columns,
            index=min(1, len(numeric_columns) - 1),
        )

        fig = create_scatter_plot(
            dataframe,
            x=x,
            y=y,
        )

    elif chart_type == "Correlation Heatmap":
        if len(numeric_columns) < 2:
            st.warning(
                "At least two numeric columns are required "
                "for a correlation heatmap."
            )
            st.stop()

        selected_columns = st.multiselect(
            "Select columns",
            numeric_columns,
            default=numeric_columns,
        )

        if len(selected_columns) < 2:
            st.warning("Select at least two numeric columns.")
            st.stop()

        fig = create_correlation_heatmap(
            dataframe,
            columns=selected_columns,
        )

    if fig is not None:
        st.plotly_chart(fig, width="stretch")

except (ValueError, TypeError) as error:
    st.error(str(error))
