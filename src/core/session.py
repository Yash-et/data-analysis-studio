import streamlit as st

from src.core.dataset import Dataset


def initialize_session() -> None:
    if "datasets" not in st.session_state:
        st.session_state.datasets = {}

    if "active_dataset" not in st.session_state:
        st.session_state.active_dataset = None

def add_dataset(dataset: Dataset) -> None:
    st.session_state.datasets[dataset.name] = dataset
    st.session_state.active_dataset = dataset.name

def get_active_dataset() -> Dataset | None:
    active_name = st.session_state.active_dataset

    if active_name is None:
        return None

    return st.session_state.datasets.get(active_name)