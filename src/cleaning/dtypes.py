import pandas as pd


def convert_column_types(
    dataframe: pd.DataFrame,
    conversions: dict[str, str],
) -> pd.DataFrame:
    """Convert selected columns to specified data types."""
    cleaned = dataframe.copy()

    invalid = [
        column for column in conversions
        if column not in cleaned.columns
    ]

    if invalid:
        raise ValueError(f"Unknown columns: {invalid}")

    for column, dtype in conversions.items():
        try:
            if dtype == "datetime":
                cleaned[column] = pd.to_datetime(
                    cleaned[column],
                    errors="raise",
                )
            else:
                cleaned[column] = cleaned[column].astype(dtype)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(
                f"Cannot convert column '{column}' to {dtype}: {error}"
            ) from error

    return cleaned