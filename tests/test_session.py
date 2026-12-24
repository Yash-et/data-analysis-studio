import pandas as pd
import streamlit as st

from src.core.dataset import Dataset
from src.core.session import (
    add_dataset,
    get_active_dataset,
    initialize_session,
)


def setup_function():
    st.session_state.clear()

def test_initialize_session():
    initialize_session()

    assert "datasets" in st.session_state
    assert st.session_state.datasets == {}
    assert st.session_state.active_dataset is None

def test_add_and_get_active_dataset():
    initialize_session()

    dataset = Dataset(
        name="sample.csv",
        dataframe=pd.DataFrame({"value": [10, 20, 30]}),
    )

    add_dataset(dataset)

    assert st.session_state.active_dataset == "sample.csv"
    assert get_active_dataset() is dataset

def test_get_active_dataset_when_empty():
    initialize_session()

    assert get_active_dataset() is None