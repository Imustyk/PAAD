import pandas as pd
from pathlib import Path

def load_data(filename: str = "excel/AI_Developer_Performance_Extended_1000.csv"):
    path = Path(__file__).resolve().parents[1] / filename
    return pd.read_csv(path)
