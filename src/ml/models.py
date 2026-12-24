import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def prepare_data(
    dataframe: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
):
    """Split numeric features and target into training and test sets."""
    if target not in dataframe.columns:
        raise ValueError(f"Unknown target column: {target}")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if dataframe.empty or len(dataframe) < 2:
        raise ValueError("At least two rows are required.")

    data = dataframe.dropna(subset=[target]).copy()

    if data[target].nunique() < 2:
        raise ValueError("Target must contain at least two unique values.")

    X = data.drop(columns=[target]).select_dtypes(include="number")
    y = data[target]

    if X.empty:
        raise ValueError("At least one numeric feature is required.")

    if X.isna().any().any():
        raise ValueError("Features contain missing values. Clean them first.")

    if stratify:
        if y.value_counts().min() < 2:
            raise ValueError(
                "Each class needs at least two samples for stratification."
            )
        stratification = y
    else:
        stratification = None

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratification,
    )


def train_regression_model(X_train, y_train):
    """Train a linear regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_classification_model(X_train, y_train):
    """Train a logistic regression model."""
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(X_train, y_train)
    return model


def evaluate_regression_model(model, X_test, y_test) -> dict:
    """Evaluate a regression model."""
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }


def evaluate_classification_model(model, X_test, y_test) -> dict:
    """Evaluate a classification model."""
    predictions = model.predict(X_test)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
    }


def predict(model, features: pd.DataFrame):
    """Generate predictions for new feature rows."""
    if features.empty:
        raise ValueError("Prediction data cannot be empty.")

    if features.isna().any().any():
        raise ValueError("Prediction data contains missing values.")

    return model.predict(features)
