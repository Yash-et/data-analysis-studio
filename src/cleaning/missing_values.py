import pandas as pd


def handle_missing_values(
    dataframe: pd.DataFrame,
    strategy: str,
    columns: list[str] | None = None,
    fill_value=None,
) -> pd.DataFrame:
    """Handle missing values using the selected strategy."""
    cleaned = dataframe.copy()

    target_columns = columns or cleaned.columns.tolist()

    if strategy == "drop":
        return cleaned.dropna(subset=target_columns)

    if strategy == "mean":
        for column in target_columns:
            cleaned[column] = cleaned[column].fillna(
                cleaned[column].mean()
            )
        return cleaned

    if strategy == "median":
        for column in target_columns:
            cleaned[column] = cleaned[column].fillna(
                cleaned[column].median()
            )
        return cleaned

    if strategy == "mode":
        for column in target_columns:
            modes = cleaned[column].mode()
            if not modes.empty:
                cleaned[column] = cleaned[column].fillna(modes.iloc[0])
        return cleaned

    if strategy == "constant":
        return cleaned.fillna(
            {column: fill_value for column in target_columns}
        )

    raise ValueError(f"Unsupported missing-value strategy: {strategy}")