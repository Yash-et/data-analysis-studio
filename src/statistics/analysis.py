
import pandas as pd
from scipy import stats


def correlation_analysis(
    dataframe: pd.DataFrame,
    method: str = "pearson",
) -> pd.DataFrame:
    """Calculate correlations between numeric columns."""
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError("Unsupported correlation method.")

    numeric = dataframe.select_dtypes(include="number")

    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric columns are required.")

    return numeric.corr(method=method)


def hypothesis_test(
    group_a: pd.Series,
    group_b: pd.Series,
    test: str = "independent_t",
) -> dict:
    """Perform a two-sided hypothesis test."""
    a = pd.to_numeric(group_a, errors="coerce").dropna()
    b = pd.to_numeric(group_b, errors="coerce").dropna()

    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group must contain at least two values.")

    if test == "independent_t":
        result = stats.ttest_ind(a, b, equal_var=False)
    elif test == "paired_t":
        if len(a) != len(b):
            raise ValueError("Paired samples must have equal lengths.")
        result = stats.ttest_rel(a, b)
    elif test == "mannwhitney":
        result = stats.mannwhitneyu(
            a, b, alternative="two-sided"
        )
    else:
        raise ValueError("Unsupported hypothesis test.")

    return {
        "test": test,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "significant": bool(result.pvalue < 0.05),
    }


def distribution_analysis(
    dataframe: pd.DataFrame,
    column: str,
) -> dict:
    """Calculate descriptive distribution metrics."""
    if column not in dataframe.columns:
        raise ValueError(f"Unknown column: {column}")

    values = pd.to_numeric(
        dataframe[column], errors="coerce"
    ).dropna()

    if values.empty:
        raise ValueError("Column has no valid numeric values.")

    return {
        "count": int(values.count()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()),
        "skewness": float(values.skew()),
        "kurtosis": float(values.kurtosis()),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def confidence_interval(
    data: pd.Series,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculate a t-distribution confidence interval for the mean."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    values = pd.to_numeric(data, errors="coerce").dropna()

    if len(values) < 2:
        raise ValueError("At least two valid observations are required.")

    mean = values.mean()
    standard_error = stats.sem(values)

    margin = stats.t.ppf(
        (1 + confidence) / 2,
        df=len(values) - 1,
    ) * standard_error

    return (
        float(mean - margin),
        float(mean + margin),
    )
