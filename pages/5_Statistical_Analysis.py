import pandas as pd
import streamlit as st

from src.core.session import (
    get_active_dataset,
    initialize_session,
)
from src.statistics.analysis import (
    confidence_interval,
    correlation_analysis,
    distribution_analysis,
    hypothesis_test,
)

st.set_page_config(
    page_title="Statistical Analysis",
    page_icon="📈",
    layout="wide",
)

initialize_session()

st.title("Statistical Analysis")
st.caption("Explore relationships, distributions, and statistical significance.")

dataset = get_active_dataset()

if dataset is None:
    st.info("Import a dataset first to perform statistical analysis.")
    st.stop()

dataframe = dataset.dataframe
numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()

st.subheader(f"Dataset: {dataset.name}")

if not numeric_columns:
    st.warning("This dataset has no numeric columns for statistical analysis.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "Correlation",
    "Hypothesis Testing",
    "Distribution",
    "Confidence Interval",
])


with tab1:
    st.subheader("Correlation Analysis")

    method = st.selectbox(
        "Correlation Method",
        ["pearson", "spearman", "kendall"],
    )

    try:
        correlation = correlation_analysis(dataframe, method)
        st.dataframe(correlation, width="stretch")
        st.caption("Values range from -1 (negative) to +1 (positive).")
    except ValueError as error:
        st.error(str(error))


with tab2:
    st.subheader("Hypothesis Testing")

    test = st.selectbox(
        "Statistical Test",
        ["independent_t", "paired_t", "mannwhitney"],
    )

    col1, col2 = st.columns(2)

    with col1:
        group_a_column = st.selectbox(
            "Group A",
            numeric_columns,
            key="hypothesis_group_a",
        )

    with col2:
        group_b_column = st.selectbox(
            "Group B",
            numeric_columns,
            index=min(1, len(numeric_columns) - 1),
            key="hypothesis_group_b",
        )

    if st.button("Run Hypothesis Test"):
        try:
            result = hypothesis_test(
                dataframe[group_a_column],
                dataframe[group_b_column],
                test=test,
            )

            st.metric("Test Statistic", f"{result['statistic']:.4f}")
            st.metric("P-value", f"{result['p_value']:.6f}")

            if result["significant"]:
                st.success(
                    "Statistically significant at the 0.05 level."
                )
            else:
                st.info(
                    "Not statistically significant at the 0.05 level."
                )

        except ValueError as error:
            st.error(str(error))


with tab3:
    st.subheader("Distribution Analysis")

    column = st.selectbox(
        "Select Numeric Column",
        numeric_columns,
        key="distribution_column",
    )

    try:
        result = distribution_analysis(dataframe, column)

        metrics = st.columns(4)

        metrics[0].metric("Count", result["count"])
        metrics[1].metric("Mean", f"{result['mean']:.3f}")
        metrics[2].metric("Median", f"{result['median']:.3f}")
        metrics[3].metric("Std. Deviation", f"{result['std']:.3f}")

        st.dataframe(
            pd.DataFrame(
                result.items(),
                columns=["Metric", "Value"],
            ),
            width="stretch",
        )

    except ValueError as error:
        st.error(str(error))


with tab4:
    st.subheader("Confidence Interval")

    column = st.selectbox(
        "Select Numeric Column",
        numeric_columns,
        key="confidence_column",
    )

    confidence = st.selectbox(
        "Confidence Level",
        [0.90, 0.95, 0.99],
        index=1,
        format_func=lambda value: f"{value:.0%}",
    )

    try:
        lower, upper = confidence_interval(
            dataframe[column],
            confidence=confidence,
        )

        st.metric("Sample Mean", f"{dataframe[column].mean():.4f}")
        st.write(f"**Lower Bound:** {lower:.4f}")
        st.write(f"**Upper Bound:** {upper:.4f}")

    except ValueError as error:
        st.error(str(error))
