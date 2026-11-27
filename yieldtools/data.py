"""Load and clean the UCI SECOM dataset."""
import pathlib

import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


def load():
    """Return (X, y, timestamp).  y = 1 for a fail, 0 for a pass.  Rows are in time order."""
    X = pd.read_csv(DATA / "secom.data", sep=r"\s+", header=None)
    X.columns = [f"S{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(DATA / "secom_labels.data", sep=" ", header=None, names=["label", "ts"], quotechar='"')
    ts = pd.to_datetime(lab.ts, dayfirst=True)
    y = (lab.label == 1).astype(int)
    return X, y, ts


def screen_features(X, max_missing=0.5):
    """Drop sensors that are mostly missing or never change.  Returns the kept column names."""
    keep = X.columns[(X.isna().mean() <= max_missing) & (X.std(skipna=True) > 0)]
    return list(keep)
