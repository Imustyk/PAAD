import pandas as pd

def clean_data(df: pd.DataFrame):
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna()
    return df

def normalize(df: pd.DataFrame, cols: list):
    df = df.copy()
    for col in cols:
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
    return df
