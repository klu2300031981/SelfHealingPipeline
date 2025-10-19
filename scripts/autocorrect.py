import pandas as pd
from sklearn.impute import SimpleImputer
from pathlib import Path

VALIDATED = Path(__file__).resolve().parents[1] / "logs" / "validated.pkl"
CLEANED = Path(__file__).resolve().parents[1] / "data" / "cleaned" / "cleaned_titanic.csv"
IMPUTED_LOG = Path(__file__).resolve().parents[1] / "logs" / "imputed_rows.csv"

def impute_and_fix():
    df = pd.read_pickle(VALIDATED)
    numeric_cols = df.select_dtypes(include=[int,float]).columns.tolist()
    imputer = SimpleImputer(strategy="median")
    if numeric_cols:
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    if "Age" in df.columns:
        df["Age"] = df["Age"].clip(lower=0, upper=120)
    CLEANED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED, index=False)
    print(f"Saved cleaned data to {CLEANED}")
    return CLEANED

if __name__ == "__main__":
    impute_and_fix()
