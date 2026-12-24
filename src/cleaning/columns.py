import pandas as pd


def drop_columns(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Drop selected columns."""
    invalid = [col for col in columns if col not in dataframe.columns]

    if invalid:
        raise ValueError(f"Unknown columns: {invalid}")

    return dataframe.drop(columns=columns).copy()


def rename_columns(
    dataframe: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """Rename selected columns."""
    invalid = [col for col in mapping if col not in dataframe.columns]

    if invalid:
        raise ValueError(f"Unknown columns: {invalid}")

    if any(not name.strip() for name in mapping.values()):
        raise ValueError("Column names cannot be empty.")

    if len(set(dataframe.rename(columns=mapping).columns)) != len(
        dataframe.columns
    ):
        raise ValueError("Renaming would create duplicate column names.")

    return dataframe.rename(columns=mapping).copy()