import pandas as pd


def remove_duplicates(
    dataframe: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Remove duplicate rows without modifying the original DataFrame."""
    if keep not in {"first", "last", False}:
        raise ValueError("keep must be 'first', 'last', or False.")

    if subset is not None:
        invalid_columns = [
            column for column in subset
            if column not in dataframe.columns
        ]
        if invalid_columns:
            raise ValueError(
                f"Unknown columns: {invalid_columns}"
            )

    return dataframe.drop_duplicates(
        subset=subset,
        keep=keep,
    ).copy()


def count_duplicates(
    dataframe: pd.DataFrame,
    subset: list[str] | None = None,
) -> int:
    """Count duplicate rows."""
    return int(dataframe.duplicated(subset=subset).sum())