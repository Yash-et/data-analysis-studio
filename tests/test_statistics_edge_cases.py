
import numpy as np
import pandas as pd
import pytest

from src.statistics.analysis import (
    confidence_interval,
    correlation_analysis,
    distribution_analysis,
    hypothesis_test,
)


def test_correlation_handles_missing_values():
    dataframe = pd.DataFrame({
        "A": [1, 2, np.nan, 4],
        "B": [2, 4, 6, 8],
    })

    result = correlation_analysis(dataframe)

    assert result.loc["A", "B"] == pytest.approx(1.0)


def test_correlation_constant_column():
    dataframe = pd.DataFrame({
        "A": [1, 1, 1, 1],
        "B": [2, 3, 4, 5],
    })

    result = correlation_analysis(dataframe)

    assert np.isnan(result.loc["A", "B"])


def test_hypothesis_test_handles_missing_values():
    group_a = pd.Series([1, 2, 3, np.nan, 5])
    group_b = pd.Series([10, 11, 12, 13, np.nan])

    result = hypothesis_test(group_a, group_b)

    assert result["p_value"] < 0.05


def test_hypothesis_test_rejects_non_numeric_groups():
    with pytest.raises(ValueError):
        hypothesis_test(
            pd.Series(["a", "b", "c"]),
            pd.Series(["x", "y", "z"]),
        )


def test_distribution_analysis_handles_missing_values():
    dataframe = pd.DataFrame({
        "score": [10, 20, np.nan, 40, 50]
    })

    result = distribution_analysis(dataframe, "score")

    assert result["count"] == 4
    assert result["mean"] == pytest.approx(30.0)


def test_distribution_analysis_rejects_all_missing_values():
    dataframe = pd.DataFrame({
        "score": [np.nan, np.nan, np.nan]
    })

    with pytest.raises(ValueError):
        distribution_analysis(dataframe, "score")


def test_confidence_interval_handles_missing_values():
    data = pd.Series([10, 12, np.nan, 16, 18])

    lower, upper = confidence_interval(data)

    assert lower < 14 < upper


def test_confidence_interval_rejects_non_numeric_values():
    data = pd.Series(["a", "b", "c"])

    with pytest.raises(ValueError):
        confidence_interval(data)
