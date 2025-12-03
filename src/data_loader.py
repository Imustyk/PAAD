import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple

def load_data(filename: str = "excel/AI_Developer_Performance_Extended_1000.csv") -> pd.DataFrame:
    """
    Load dataset from CSV file.

    Args:
        filename: Path to the CSV file relative to project root

    Returns:
        pandas.DataFrame: Loaded dataset
    """
    path = Path(__file__).resolve().parents[1] / filename
    return pd.read_csv(path)

def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate comprehensive data summary including basic statistics,
    data types, missing values, and duplicates.

    Args:
        df: Input dataframe

    Returns:
        Dictionary containing data summary
    """
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicates': df.duplicated().sum(),
        'duplicate_percentage': (df.duplicated().sum() / len(df) * 100),
        'numerical_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
        'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist()
    }

    # Add statistical summary for numerical columns
    if summary['numerical_columns']:
        summary['numerical_stats'] = df[summary['numerical_columns']].describe().to_dict()

    return summary

def get_correlation_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate correlation and covariance matrices for numerical columns.

    Args:
        df: Input dataframe

    Returns:
        Tuple of (correlation_matrix, covariance_matrix)
    """
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) == 0:
        return pd.DataFrame(), pd.DataFrame()

    corr_matrix = df[numerical_cols].corr()
    cov_matrix = df[numerical_cols].cov()

    return corr_matrix, cov_matrix

def print_data_overview(df: pd.DataFrame) -> None:
    """
    Print a comprehensive overview of the dataset.

    Args:
        df: Input dataframe
    """
    summary = get_data_summary(df)

    print("=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)
    print(f"Shape: {summary['shape'][0]} rows × {summary['shape'][1]} columns")
    print(f"Duplicates: {summary['duplicates']} ({summary['duplicate_percentage']:.2f}%)")
    print()

    print("DATA TYPES:")
    for col, dtype in summary['dtypes'].items():
        print(f"  {col}: {dtype}")
    print()

    print("MISSING VALUES:")
    total_missing = sum(summary['missing_values'].values())
    if total_missing > 0:
        for col, count in summary['missing_values'].items():
            if count > 0:
                pct = summary['missing_percentage'][col]
                print(f"  {col}: {count} ({pct:.2f}%)")
    else:
        print("  No missing values found")
    print()

    if summary['numerical_columns']:
        print(f"NUMERICAL COLUMNS ({len(summary['numerical_columns'])}):")
        for col in summary['numerical_columns']:
            print(f"  {col}")
    print()

    if summary['categorical_columns']:
        print(f"CATEGORICAL COLUMNS ({len(summary['categorical_columns'])}):")
        for col in summary['categorical_columns']:
            print(f"  {col}")
    print()

    if summary['datetime_columns']:
        print(f"DATETIME COLUMNS ({len(summary['datetime_columns'])}):")
        for col in summary['datetime_columns']:
            print(f"  {col}")
    print()

    print("NUMERICAL STATISTICS:")
    if 'numerical_stats' in summary:
        stats_df = pd.DataFrame(summary['numerical_stats'])
        print(stats_df.round(2))
    print("=" * 50)
