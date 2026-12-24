
import streamlit as st

from src.cleaning.columns import drop_columns, rename_columns
from src.cleaning.dtypes import convert_column_types
from src.cleaning.duplicates import remove_duplicates
from src.cleaning.missing_values import handle_missing_values
from src.cleaning.outliers import handle_outliers
from src.core.config import APP_NAME
from src.core.dataset import Dataset
from src.core.session import (
    add_dataset,
    get_active_dataset,
    initialize_session,
)

st.set_page_config(
    page_title=f"Data Cleaning | {APP_NAME}",
    page_icon="🧹",
    layout="wide",
)

initialize_session()

st.title("🧹 Data Cleaning")
st.caption("Clean your data with preview and confirmation.")

datasets = st.session_state.datasets

if not datasets:
    st.info("Import a dataset first using the Data Import page.")
    st.stop()

selected_name = st.selectbox(
    "Active dataset",
    options=list(datasets.keys()),
    index=list(datasets.keys()).index(
        st.session_state.active_dataset
    ),
)

st.session_state.active_dataset = selected_name
active_dataset = get_active_dataset()

if active_dataset is None:
    st.warning("No active dataset selected.")
    st.stop()

dataframe = active_dataset.dataframe
all_columns = dataframe.columns.tolist()
numeric_columns = dataframe.select_dtypes(
    include="number"
).columns.tolist()

st.write(
    f"Working with **{active_dataset.name}** "
    f"({len(dataframe):,} rows × {len(all_columns)} columns)"
)

st.divider()

operation = st.selectbox(
    "Select cleaning operation",
    [
        "Handle Missing Values",
        "Remove Duplicates",
        "Drop Columns",
        "Rename Columns",
        "Convert Data Types",
        "Handle Outliers",
    ],
)

cleaned_dataframe = None

if operation == "Handle Missing Values":
    strategy = st.selectbox(
        "Strategy",
        ["drop", "mean", "median", "mode", "constant"],
    )

    if strategy in {"mean", "median"}:
        available_columns = numeric_columns
    else:
        available_columns = all_columns

    columns = st.multiselect(
        "Select columns",
        available_columns,
        default=available_columns,
    )

    fill_value = None

    if strategy == "constant":
        fill_value = st.text_input("Replacement value")

    if st.button("Apply Cleaning"):
        if not columns:
            st.warning("Select at least one column.")
        else:
            cleaned_dataframe = handle_missing_values(
                dataframe,
                strategy,
                columns=columns,
                fill_value=fill_value,
            )

elif operation == "Remove Duplicates":
    subset = st.multiselect(
        "Columns to check (leave empty for all columns)",
        all_columns,
    )

    keep = st.selectbox(
        "Keep which occurrence?",
        ["first", "last", "none"],
    )

    if st.button("Apply Cleaning"):
        cleaned_dataframe = remove_duplicates(
            dataframe,
            subset=subset or None,
            keep=False if keep == "none" else keep,
        )

elif operation == "Drop Columns":
    columns = st.multiselect(
        "Select columns to remove",
        all_columns,
    )

    if st.button("Apply Cleaning"):
        if not columns:
            st.warning("Select at least one column.")
        else:
            cleaned_dataframe = drop_columns(
                dataframe,
                columns,
            )

elif operation == "Rename Columns":
    columns = st.multiselect(
        "Select columns to rename",
        all_columns,
    )

    mapping = {}

    for column in columns:
        new_name = st.text_input(
            f"New name for {column}",
            key=f"rename_{column}",
        )

        if new_name.strip():
            mapping[column] = new_name.strip()

    if st.button("Apply Cleaning"):
        if not mapping:
            st.warning("Enter at least one new column name.")
        else:
            cleaned_dataframe = rename_columns(
                dataframe,
                mapping,
            )

elif operation == "Convert Data Types":
    columns = st.multiselect(
        "Select columns",
        all_columns,
    )

    dtype = st.selectbox(
        "Target data type",
        ["string", "int64", "float64", "boolean", "datetime"],
    )

    if st.button("Apply Cleaning"):
        if not columns:
            st.warning("Select at least one column.")
        else:
            cleaned_dataframe = convert_column_types(
                dataframe,
                {column: dtype for column in columns},
            )

elif operation == "Handle Outliers":
    columns = st.multiselect(
        "Select numeric columns",
        numeric_columns,
    )

    strategy = st.selectbox(
        "Strategy",
        ["remove", "cap"],
    )

    factor = st.number_input(
        "IQR factor",
        min_value=0.1,
        value=1.5,
        step=0.1,
    )

    if st.button("Apply Cleaning"):
        if not columns:
            st.warning("Select at least one numeric column.")
        else:
            cleaned_dataframe = handle_outliers(
                dataframe,
                columns,
                strategy=strategy,
                factor=factor,
            )

if cleaned_dataframe is not None:
    st.session_state.pending_cleaned_dataframe = cleaned_dataframe
    st.session_state.pending_dataset_name = active_dataset.name

pending = st.session_state.get("pending_cleaned_dataframe")
pending_name = st.session_state.get("pending_dataset_name")

if pending is not None:
    st.divider()
    st.subheader("Cleaning Preview")

    if pending_name != active_dataset.name:
        st.warning(
            "The active dataset has changed. "
            "Discard this preview before continuing."
        )
    else:
        original_rows = len(dataframe)
        cleaned_rows = len(pending)

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Rows", f"{original_rows:,}")
        col2.metric("Cleaned Rows", f"{cleaned_rows:,}")
        col3.metric(
            "Rows Removed",
            f"{original_rows - cleaned_rows:,}",
        )

        st.dataframe(
            pending.head(20),
            width="stretch",
        )

        confirm_col, cancel_col = st.columns(2)

        with confirm_col:
            if st.button(
                "Confirm and Save Changes",
                type="primary",
                use_container_width=True,
            ):
                updated_dataset = Dataset(
                    name=active_dataset.name,
                    dataframe=pending.copy(),
                    source=active_dataset.source,
                )

                add_dataset(updated_dataset)

                del st.session_state.pending_cleaned_dataframe
                del st.session_state.pending_dataset_name

                st.success("Cleaning changes saved successfully!")
                st.rerun()

        with cancel_col:
            if st.button(
                "Cancel Changes",
                use_container_width=True,
            ):
                del st.session_state.pending_cleaned_dataframe
                del st.session_state.pending_dataset_name
                st.rerun()
