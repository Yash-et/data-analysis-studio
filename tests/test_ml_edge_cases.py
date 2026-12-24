
import numpy as np
import pandas as pd
import pytest

from src.ml.models import (
    predict,
    prepare_data,
    train_classification_model,
    train_regression_model,
)


def test_prepare_data_requires_two_rows():
    dataframe = pd.DataFrame({
        "feature": [1],
        "target": [2],
    })

    with pytest.raises(ValueError):
        prepare_data(dataframe, "target")


def test_prepare_data_requires_multiple_target_values():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [5, 5, 5, 5],
    })

    with pytest.raises(ValueError):
        prepare_data(dataframe, "target")


def test_prepare_data_requires_numeric_features():
    dataframe = pd.DataFrame({
        "category": ["A", "B", "C", "D"],
        "target": [1, 2, 3, 4],
    })

    with pytest.raises(ValueError):
        prepare_data(dataframe, "target")


def test_prepare_data_stratification_requires_two_samples_per_class():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5],
        "target": ["A", "A", "A", "A", "B"],
    })

    with pytest.raises(ValueError):
        prepare_data(dataframe, "target", stratify=True)


def test_prepare_data_rejects_missing_target_values():
    dataframe = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [1, np.nan, 3, 4],
    })

    result = prepare_data(dataframe, "target")

    assert sum(len(part) for part in (result[1],)) == 1


def test_regression_model_rejects_empty_training_data():
    with pytest.raises(ValueError):
        train_regression_model(
            pd.DataFrame(columns=["A"]),
            pd.Series(dtype=float),
        )


def test_classification_model_rejects_single_class():
    with pytest.raises(ValueError):
        train_classification_model(
            pd.DataFrame({"A": [1, 2, 3]}),
            pd.Series(["A", "A", "A"]),
        )


def test_predict_rejects_missing_feature_values():
    X_train = pd.DataFrame({"A": [1, 2, 3, 4]})
    y_train = pd.Series([2, 4, 6, 8])

    model = train_regression_model(X_train, y_train)

    invalid = pd.DataFrame({"A": [np.nan]})

    with pytest.raises(ValueError):
        predict(model, invalid)
