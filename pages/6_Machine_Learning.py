import pandas as pd
import streamlit as st

from src.core.session import (
    get_active_dataset,
    initialize_session,
)
from src.ml.models import (
    evaluate_classification_model,
    evaluate_regression_model,
    predict,
    prepare_data,
    train_classification_model,
    train_regression_model,
)

st.set_page_config(
    page_title="Machine Learning",
    page_icon="🤖",
    layout="wide",
)

initialize_session()

st.title("Basic Machine Learning")
st.caption("Train models, evaluate performance, and generate predictions.")

dataset = get_active_dataset()

if dataset is None:
    st.info("Import a dataset first to use machine learning.")
    st.stop()

dataframe = dataset.dataframe

st.subheader(f"Dataset: {dataset.name}")
st.caption(f"{dataset.rows:,} rows · {dataset.columns} columns")

target = st.selectbox(
    "Select target column",
    dataframe.columns.tolist(),
)

task = st.selectbox(
    "Machine Learning Task",
    ["Regression", "Classification"],
)

test_size = st.slider(
    "Test set size",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05,
)

if st.button("Train Model", type="primary"):
    try:
        X_train, X_test, y_train, y_test = prepare_data(
            dataframe,
            target,
            test_size=test_size,
            stratify=(task == "Classification"),
        )

        if task == "Regression":
            model = train_regression_model(X_train, y_train)
            metrics = evaluate_regression_model(
                model, X_test, y_test
            )
        else:
            model = train_classification_model(X_train, y_train)
            metrics = evaluate_classification_model(
                model, X_test, y_test
            )

        st.session_state["ml_model"] = model
        st.session_state["ml_metrics"] = metrics
        st.session_state["ml_features"] = X_train.columns.tolist()
        st.session_state["ml_task"] = task
        st.session_state["ml_dataset"] = dataset.name
        st.session_state["ml_target"] = target

        st.success("Model trained successfully!")

    except (ValueError, TypeError) as error:
        st.error(str(error))


model = st.session_state.get("ml_model")

if (
    model is not None
    and st.session_state.get("ml_dataset") == dataset.name
    and st.session_state.get("ml_target") == target
    and st.session_state.get("ml_task") == task
):
    st.divider()
    st.subheader("Model Evaluation")

    metrics = st.session_state["ml_metrics"]

    if task == "Regression":
        columns = st.columns(4)

        columns[0].metric("MAE", f"{metrics['mae']:.4f}")
        columns[1].metric("MSE", f"{metrics['mse']:.4f}")
        columns[2].metric("RMSE", f"{metrics['rmse']:.4f}")
        columns[3].metric("R²", f"{metrics['r2']:.4f}")
    else:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}",
        )

    st.divider()
    st.subheader("Make a Prediction")
    st.caption("Enter values for the model's numeric features.")

    feature_columns = st.session_state["ml_features"]
    prediction_values = {}

    with st.form("prediction_form"):
        for column in feature_columns:
            default_value = float(
                pd.to_numeric(
                    dataframe[column], errors="coerce"
                ).mean()
            )

            if not pd.notna(default_value):
                default_value = 0.0

            prediction_values[column] = st.number_input(
                column,
                value=default_value,
                key=f"prediction_{column}",
            )

        submitted = st.form_submit_button("Generate Prediction")

    if submitted:
        try:
            input_data = pd.DataFrame(
                [prediction_values],
                columns=feature_columns,
            )

            result = predict(model, input_data)

            st.success(f"Prediction: {result[0]}")

        except (ValueError, TypeError) as error:
            st.error(str(error))
