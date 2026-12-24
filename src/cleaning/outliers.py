import pandas as pd


def handle_outliers(
    dataframe: pd.DataFrame,
    columns: list[str],
    strategy: str = "remove",
    factor: float = 1.5,
) -> pd.DataFrame:
    """Handle numeric outliers using the IQR method."""
    if strategy not in {"remove", "cap"}:
        raise ValueError("Strategy must be 'remove' or 'cap'.")

    if factor <= 0:
        raise ValueError("IQR factor must be greater than zero.")

    invalid = [
        column for column in columns
        if column not in dataframe.columns
    ]

    if invalid:
        raise ValueError(f"Unknown columns: {invalid}")

    non_numeric = [
        column for column in columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]

    if non_numeric:
        raise ValueError(f"Columns must be numeric: {non_numeric}")

    cleaned = dataframe.copy()

    for column in columns:
        q1 = cleaned[column].quantile(0.25)
        q3 = cleaned[column].quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - factor * iqr
        upper_bound = q3 + factor * iqr

        if strategy == "remove":
            cleaned = cleaned[
                cleaned[column].between(
                    lower_bound, upper_bound
                ) | cleaned[column].isna()
            ]
        else:
            cleaned[column] = cleaned[column].clip(
                lower=lower_bound,
                upper=upper_bound,
            )

    return cleaned.copy()