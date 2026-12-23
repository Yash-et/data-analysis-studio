import streamlit as st

st.set_page_config(
    page_title="Data Analysis Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 Data Analysis Studio")

st.markdown(
    """
    ### Welcome to Data Analysis Studio

    An interactive platform for exploring, cleaning,
    analyzing, and visualizing datasets.

    **Version:** 1.0.0
    """
)

st.info(
    "Your data analysis workspace is being prepared. "
    "Start by importing a dataset in the Data Import module."
)
