import pandas as pd
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "titanic.csv"
PKL = Path(__file__).resolve().parents[1] / "logs" / "raw.pkl"

def read_csv(path=RAW):
    return pd.read_csv(path)

def save_pickle(df, path=PKL):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)

if __name__ == "__main__":
    df = read_csv()
    save_pickle(df)
    print(f"Read {len(df)} rows from {RAW}")
