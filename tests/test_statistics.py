
import pandas as pd
import pytest

from src.statistics.analysis import (
    confidence_interval,
    correlation_analysis,
    distribution_analysis,
    hypothesis_test,
)


def test_correlation_analysis():
    dataframe = pd.DataFrame({
        "A": [1, 2, 3, 4],
        "B": [2, 4, 6, 8],
        "C": [4, 3, 2, 1],
    })

    result = correlation_analysis(dataframe)

    assert result.loc["A", "B"] == pytest.approx(1.0)
    assert result.loc["A", "C"] == pytest.approx(-1.0)


def test_correlation_methods():
    dataframe = pd.DataFrame({
        "A": [1, 2, 3],
        "B": [3, 2, 1],
    })

    result = correlation_analysis(dataframe, method="spearman")

    assert result.loc["A", "B"] == pytest.approx(-1.0)


def test_correlation_invalid_method():
    dataframe = pd.DataFrame({"A": [1, 2], "B": [2, 3]})

    with pytest.raises(ValueError):
        correlation_analysis(dataframe, method="invalid")


def test_correlation_requires_two_numeric_columns():
    dataframe = pd.DataFrame({"A": [1, 2], "B": ["x", "y"]})

    with pytest.raises(ValueError):
        correlation_analysis(dataframe)


def test_independent_hypothesis_test():
    group_a = pd.Series([1, 2, 3, 4, 5])
    group_b = pd.Series([10, 11, 12, 13, 14])

    result = hypothesis_test(group_a, group_b)

    assert result["test"] == "independent_t"
    assert result["p_value"] < 0.05
    assert result["significant"] is True


def test_paired_hypothesis_test():
    group_a = pd.Series([1, 3, 5, 7, 9])
    group_b = pd.Series([2, 4, 7, 8, 12])

    result = hypothesis_test(group_a, group_b, test="paired_t")

    assert result["test"] == "paired_t"
    assert result["p_value"] < 0.05


def test_mannwhitney_hypothesis_test():
    group_a = pd.Series([1, 2, 3, 4])
    group_b = pd.Series([10, 11, 12, 13])

    result = hypothesis_test(
        group_a,
        group_b,
        test="mannwhitney",
    )

    assert result["test"] == "mannwhitney"
    assert result["p_value"] < 0.05


def test_hypothesis_test_rejects_small_groups():
    with pytest.raises(ValueError):
        hypothesis_test(pd.Series([1]), pd.Series([2, 3]))


def test_paired_test_requires_equal_lengths():
    with pytest.raises(ValueError):
        hypothesis_test(
            pd.Series([1, 2, 3]),
            pd.Series([2, 3]),
            test="paired_t",
        )


def test_hypothesis_test_rejects_invalid_test():
    with pytest.raises(ValueError):
        hypothesis_test(
            pd.Series([1, 2]),
            pd.Series([3, 4]),
            test="invalid",
        )


def test_distribution_analysis():
    dataframe = pd.DataFrame({"score": [10, 20, 30, 40, 50]})

    result = distribution_analysis(dataframe, "score")

    assert result["count"] == 5
    assert result["mean"] == pytest.approx(30.0)
    assert result["median"] == pytest.approx(30.0)
    assert result["minimum"] == 10
    assert result["maximum"] == 50


def test_distribution_analysis_rejects_missing_column():
    dataframe = pd.DataFrame({"score": [10, 20, 30]})

    with pytest.raises(ValueError):
        distribution_analysis(dataframe, "unknown")


def test_distribution_analysis_rejects_non_numeric_data():
    dataframe = pd.DataFrame({"category": ["A", "B", "C"]})

    with pytest.raises(ValueError):
        distribution_analysis(dataframe, "category")


def test_confidence_interval():
    data = pd.Series([10, 12, 14, 16, 18])

    lower, upper = confidence_interval(data)

    assert lower < 14 < upper
    assert lower == pytest.approx(10.07, abs=0.1)
    assert upper == pytest.approx(17.93, abs=0.1)


def test_confidence_interval_custom_level():
    data = pd.Series([10, 12, 14, 16, 18])

    lower_90, upper_90 = confidence_interval(data, confidence=0.90)
    lower_95, upper_95 = confidence_interval(data, confidence=0.95)

    assert upper_90 - lower_90 < upper_95 - lower_95


def test_confidence_interval_invalid_level():
    with pytest.raises(ValueError):
        confidence_interval(pd.Series([1, 2, 3]), confidence=1.0)


def test_confidence_interval_requires_two_values():
    with pytest.raises(ValueError):
        confidence_interval(pd.Series([10]))
