from ingest import read_csv, save_pickle
from schema import validate_and_save
from anomaly import detect_anomalies
from autocorrect import impute_and_fix
import subprocess

def run_all():
    df = read_csv()
    save_pickle(df)
    validate_and_save()
    detect_anomalies()
    cleaned = impute_and_fix()
    try:
        subprocess.run(["dvc","add", str(cleaned)], check=True)
        print("DVC tracked cleaned file.")
    except:
        print("DVC add failed. Make sure DVC initialized.")

if __name__ == "__main__":
    run_all()
