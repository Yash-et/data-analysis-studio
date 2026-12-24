
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from src.ml.models import (
    evaluate_classification_model,
    evaluate_regression_model,
    predict,
    prepare_data,
    train_classification_model,
    train_regression_model,
)


@pytest.fixture
def regression_data():
    X, y = make_regression(
        n_samples=100,
        n_features=3,
        noise=5,
        random_state=42,
    )
    dataframe = pd.DataFrame(X, columns=["A", "B", "C"])
    dataframe["target"] = y
    return dataframe


@pytest.fixture
def classification_data():
    X, y = make_classification(
        n_samples=100,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    dataframe = pd.DataFrame(X, columns=["A", "B", "C", "D"])
    dataframe["target"] = y
    return dataframe


def test_prepare_data(regression_data):
    X_train, X_test, y_train, y_test = prepare_data(
        regression_data, "target"
    )

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_prepare_data_stratified(classification_data):
    X_train, X_test, y_train, y_test = prepare_data(
        classification_data,
        "target",
        stratify=True,
    )

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert set(y_train.unique()) == set(y_test.unique())


def test_prepare_data_unknown_target(regression_data):
    with pytest.raises(ValueError):
        prepare_data(regression_data, "unknown")


def test_prepare_data_invalid_test_size(regression_data):
    with pytest.raises(ValueError):
        prepare_data(regression_data, "target", test_size=1.0)


def test_prepare_data_missing_features(regression_data):
    regression_data.loc[0, "A"] = np.nan

    with pytest.raises(ValueError):
        prepare_data(regression_data, "target")


def test_train_and_evaluate_regression(regression_data):
    X_train, X_test, y_train, y_test = prepare_data(
        regression_data, "target"
    )

    model = train_regression_model(X_train, y_train)
    metrics = evaluate_regression_model(model, X_test, y_test)

    assert metrics["mae"] >= 0
    assert metrics["mse"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["r2"] > 0.8


def test_train_and_evaluate_classification(classification_data):
    X_train, X_test, y_train, y_test = prepare_data(
        classification_data,
        "target",
        stratify=True,
    )

    model = train_classification_model(X_train, y_train)
    metrics = evaluate_classification_model(model, X_test, y_test)

    assert 0 <= metrics["accuracy"] <= 1
    assert metrics["accuracy"] > 0.7


def test_regression_prediction(regression_data):
    X_train, X_test, y_train, _ = prepare_data(
        regression_data, "target"
    )

    model = train_regression_model(X_train, y_train)
    predictions = predict(model, X_test)

    assert len(predictions) == len(X_test)


def test_classification_prediction(classification_data):
    X_train, X_test, y_train, _ = prepare_data(
        classification_data,
        "target",
        stratify=True,
    )

    model = train_classification_model(X_train, y_train)
    predictions = predict(model, X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset(set(y_train.unique()))


def test_predict_rejects_empty_data(regression_data):
    X_train, _, y_train, _ = prepare_data(
        regression_data, "target"
    )

    model = train_regression_model(X_train, y_train)

    with pytest.raises(ValueError):
        predict(model, X_train.iloc[0:0])


def test_predict_rejects_missing_values(regression_data):
    X_train, _, y_train, _ = prepare_data(
        regression_data, "target"
    )

    model = train_regression_model(X_train, y_train)
    invalid = X_train.iloc[:2].copy()
    invalid.iloc[0, 0] = np.nan

    with pytest.raises(ValueError):
        predict(model, invalid)
