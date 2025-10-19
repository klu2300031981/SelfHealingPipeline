import pandera as pa
from pandera import Column, Check
import pandas as pd
from pathlib import Path

PKL = Path(__file__).resolve().parents[1] / "logs" / "raw.pkl"
VALIDATED = Path(__file__).resolve().parents[1] / "logs" / "validated.pkl"

schema = pa.DataFrameSchema({
    "PassengerId": Column(int, nullable=False),
    "Pclass": Column(int, Check.isin([1,2,3]), nullable=False),
    "Name": Column(str, nullable=False),
    "Sex": Column(str, Check.isin(["male","female"]), nullable=False),
    "Age": Column(pa.Float, Check.in_range(0, 120), nullable=True),
    "SibSp": Column(int, Check.ge(0), nullable=False),
    "Parch": Column(int, Check.ge(0), nullable=False),
    "Ticket": Column(str, nullable=True),
    "Fare": Column(float, Check.ge(0), nullable=True),
    "Cabin": Column(str, nullable=True),
    "Embarked": Column(str, Check.isin(["C","Q","S"]), nullable=True)
})

def validate_and_save():
    df = pd.read_pickle(PKL)
    df.columns = [c.strip() for c in df.columns]
    validated = schema.validate(df, lazy=True)
    validated.to_pickle(VALIDATED)
    print(f"Validated {len(validated)} rows. Saved to {VALIDATED}")

if __name__ == "__main__":
    validate_and_save()
