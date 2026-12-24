import pandas as pd


def dataset_overview(dataframe: pd.DataFrame) -> dict:
    return {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "memory_usage_mb": round(
            dataframe.memory_usage(index=True, deep=True).sum()
            / (1024 ** 2),
            2,
        ),
        "duplicate_rows": int(dataframe.duplicated().sum()),
    }

def column_information(dataframe: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Column": dataframe.columns,
            "Data Type": dataframe.dtypes.astype(str).values,
            "Non-Null Count": dataframe.notna().sum().values,
            "Missing Count": dataframe.isna().sum().values,
        }
    )

def missing_value_analysis(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    missing_count = dataframe.isna().sum()

    return pd.DataFrame(
        {
            "Missing Values": missing_count,
            "Missing Percentage": (
                dataframe.isna().mean() * 100
            ).round(2),
        }
    )

def duplicate_count(dataframe: pd.DataFrame) -> int:
    return int(dataframe.duplicated().sum())

def unique_value_counts(dataframe: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Column": dataframe.columns,
            "Unique Values": [
                dataframe[column].nunique()
                for column in dataframe.columns
            ],
        }
    )

def descriptive_statistics(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    return dataframe.describe(include="all").T
