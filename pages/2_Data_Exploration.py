
import streamlit as st

from src.analysis.exploration import (
    column_information,
    dataset_overview,
    descriptive_statistics,
    missing_value_analysis,
    unique_value_counts,
)
from src.core.config import APP_NAME
from src.core.session import (
    get_active_dataset,
    initialize_session,
)

st.set_page_config(
    page_title=f"Data Exploration | {APP_NAME}",
    page_icon="🔎",
    layout="wide",
)

initialize_session()

st.title("🔎 Data Exploration")
st.caption("Understand your dataset before making changes.")

datasets = st.session_state.datasets

if not datasets:
    st.info(
        "No datasets available. Please import a dataset "
        "using the Data Import page first."
    )
    st.stop()

# Dataset selection
dataset_names = list(datasets.keys())

active_name = st.session_state.active_dataset

if active_name not in dataset_names:
    active_name = dataset_names[0]

selected_name = st.selectbox(
    "Select dataset",
    options=dataset_names,
    index=dataset_names.index(active_name),
)

st.session_state.active_dataset = selected_name
active_dataset = get_active_dataset()

if active_dataset is None:
    st.warning("Unable to load the selected dataset.")
    st.stop()

df = active_dataset.dataframe

st.divider()

# 1. Dataset overview
st.subheader("Dataset Overview")

overview = dataset_overview(df)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Rows", f"{overview['rows']:,}")
col2.metric("Columns", overview["columns"])
col3.metric(
    "Memory Usage",
    f"{overview['memory_usage_mb']} MB",
)
col4.metric(
    "Duplicate Rows",
    overview["duplicate_rows"],
)

st.divider()

# Exploration sections
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Column Information",
        "Statistics",
        "Missing Values",
        "Unique Values",
        "Data Preview",
    ]
)

with tab1:
    st.subheader("Column Information")

    st.dataframe(
        column_information(df),
        width="stretch",
        hide_index=True,
    )

with tab2:
    st.subheader("Descriptive Statistics")

    st.dataframe(
        descriptive_statistics(df),
        width="stretch",
    )

with tab3:
    st.subheader("Missing Value Analysis")

    missing = missing_value_analysis(df)

    st.dataframe(
        missing,
        width="stretch",
    )

    total_missing = int(df.isna().sum().sum())
    total_cells = df.size

    if total_missing == 0:
        st.success("No missing values found.")
    else:
        percentage = (
            total_missing / total_cells * 100
            if total_cells
            else 0
        )

        st.warning(
            f"{total_missing:,} missing values found "
            f"({percentage:.2f}% of all cells)."
        )

with tab4:
    st.subheader("Unique Value Counts")

    st.dataframe(
        unique_value_counts(df),
        width="stretch",
        hide_index=True,
    )

with tab5:
    st.subheader("Data Preview")

    st.dataframe(
        df.head(20),
        width="stretch",
        hide_index=True,
    )
