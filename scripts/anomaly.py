import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from pathlib import Path

VALIDATED = Path(__file__).resolve().parents[1] / "logs" / "validated.pkl"
DETECTED = Path(__file__).resolve().parents[1] / "logs" / "anomalies.npy"

def train_detector(X):
    clf = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    clf.fit(X)
    return clf

def detect_anomalies():
    df = pd.read_pickle(VALIDATED)
    numeric = df.select_dtypes(include=[int,float]).fillna(0)
    clf = train_detector(numeric)
    preds = clf.predict(numeric)
    anomalies_idx = np.where(preds == -1)[0]
    np.save(DETECTED, anomalies_idx)
    print(f"Detected {len(anomalies_idx)} anomalies.")
    return anomalies_idx

if __name__ == "__main__":
    detect_anomalies()
