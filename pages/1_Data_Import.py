import pandas as pd
import streamlit as st

from src.core.config import (
    APP_NAME,
    MAX_UPLOAD_SIZE_MB,
    SUPPORTED_FILE_TYPES,
)
from src.core.dataset import Dataset
from src.core.session import (
    add_dataset,
    get_active_dataset,
    initialize_session,
)
from src.data.loader import load_dataframe

st.set_page_config(
    page_title=f"Data Import | {APP_NAME}",
    page_icon="📂",
    layout="wide",
)

initialize_session()

st.title("📂 Data Import")
st.caption("Upload, inspect, and manage your datasets.")

uploaded_file = st.file_uploader(
    "Choose a dataset",
    type=SUPPORTED_FILE_TYPES,
    help=f"Maximum file size: {MAX_UPLOAD_SIZE_MB} MB",
)

if uploaded_file is not None:
    try:
        dataframe = load_dataframe(uploaded_file)

        dataset = Dataset(
            name=uploaded_file.name,
            dataframe=dataframe,
            source="upload",
        )

        add_dataset(dataset)
        st.success(f"Successfully imported {uploaded_file.name}")

    except (ValueError, pd.errors.ParserError, OSError) as error:
        st.error(f"Unable to import file: {error}")

datasets = st.session_state.datasets

if datasets:
    st.divider()
    st.subheader("Dataset Workspace")

    selected_name = st.selectbox(
        "Active dataset",
        options=list(datasets.keys()),
        index=list(datasets.keys()).index(
            st.session_state.active_dataset
        ),
    )

    st.session_state.active_dataset = selected_name
    active_dataset = get_active_dataset()

    if active_dataset is not None:
        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", f"{active_dataset.rows:,}")
        col2.metric("Columns", active_dataset.columns)
        col3.metric(
            "Memory Usage",
            f"{active_dataset.memory_usage_mb} MB",
        )

        st.subheader("Data Preview")

        st.dataframe(
            active_dataset.dataframe.head(10),
            width="stretch",
        )

        st.subheader("Column Information")

        column_info = active_dataset.dataframe.dtypes.astype(str)
        column_info = column_info.rename("Data Type").reset_index()
        column_info.columns = ["Column", "Data Type"]

        st.dataframe(
            column_info,
            width="stretch",
            hide_index=True,
        )
else:
    st.info("No datasets imported yet. Upload a file to get started.")