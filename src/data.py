"""Verified source files and position-preserving access to the fixed partitions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MANIFEST = ROOT / "configs/telco_split_manifest.json"
CSV_HASH = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
MANIFEST_HASH = "a3ddbc1425ca6288e07c24794d28e2c23ab8c63a3c4277084f267b43a155b7d9"
FIELDS = ("customerID gender SeniorCitizen Partner Dependents tenure PhoneService MultipleLines "
          "InternetService OnlineSecurity OnlineBackup DeviceProtection TechSupport StreamingTV "
          "StreamingMovies Contract PaperlessBilling PaymentMethod MonthlyCharges TotalCharges Churn").split()
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_positions(items, upper):
    if not isinstance(items, list) or not items or any(type(v) is not int for v in items):
        raise ValueError("Index list must contain integers")
    if len(set(items)) != len(items) or min(items) < 0 or max(items) >= upper:
        raise ValueError("Duplicate or out-of-range indices")
    return np.array(items, dtype=np.int64)


def validate_indices(doc):
    """Check split and every relative fold, including exactly-once OOF coverage."""
    if doc["source_sha256"] != CSV_HASH or doc["source_file"] != CSV.name:
        raise ValueError("Unexpected manifest data source")
    split, cv = doc["split"], doc["cv"]
    if (split["random_state"], cv["random_state"], cv["n_splits"], cv["shuffle"]) != (42, 42, 5, True):
        raise ValueError("Unexpected split metadata")
    dev = checked_positions(split["development_indices"], 7043)
    test = checked_positions(split["test_indices"], 7043)
    if (len(dev), len(test)) != (5634, 1409) or np.intersect1d(dev, test).size:
        raise ValueError("Development/holdout split does not partition the rows")
    folds, coverage = [], np.zeros(len(dev), dtype=int)
    if len(cv["folds"]) != 5:
        raise ValueError("Expected five outer folds")
    for i, fold in enumerate(cv["folds"], 1):
        tr = checked_positions(fold["train_positions"], len(dev))
        va = checked_positions(fold["validation_positions"], len(dev))
        if fold["fold"] != i or len(tr) + len(va) != len(dev) or np.intersect1d(tr, va).size:
            raise ValueError("Outer training and validation positions do not partition development")
        folds.append((tr, va))
        coverage[va] += 1
    if not np.all(coverage == 1):
        raise ValueError("Outer validation coverage must be exactly once")
    return dev, test, folds


def _verified_inputs():
    if not CSV.is_file():
        raise FileNotFoundError("Missing study CSV. Run: python -m experiments.prepare_data")
    hashes = {"csv_sha256": file_sha256(CSV), "manifest_sha256": file_sha256(MANIFEST)}
    if hashes != {"csv_sha256": CSV_HASH, "manifest_sha256": MANIFEST_HASH}:
        raise ValueError(f"Source SHA-256 mismatch: {hashes}")
    return hashes, validate_indices(json.loads(MANIFEST.read_text(encoding="utf-8")))


def validate_sources():
    return _verified_inputs()[0]


def map_labels(labels):
    encoded = labels.map({"No": 0, "Yes": 1})
    if encoded.isna().any():
        raise ValueError("Missing or unexpected Churn label")
    return encoded.astype(int)


def _partition(indices):
    keep = set(indices.tolist())
    # Row 0 is the header. Parse only the selected data rows, then undo CSV order.
    rows = pd.read_csv(CSV, skiprows=lambda line: line > 0 and line - 1 not in keep,
                       dtype={"SeniorCitizen": str, "TotalCharges": str}, encoding="utf-8")
    if list(rows) != FIELDS or len(rows) != len(indices):
        raise ValueError("Unexpected CSV schema or truncated partition")
    rows.index = sorted(keep)
    rows = rows.loc[indices].reset_index(drop=True)
    return rows.drop(columns=["customerID", "Churn"]), map_labels(rows.Churn)


def load_dev():
    """Return raw predictors, labels, original row IDs and relative outer folds."""
    _, (dev, _, folds) = _verified_inputs()
    return *_partition(dev), dev, folds


def load_holdout():
    """Private to the gated, explicitly authorized test command."""
    _, (_, test, _) = _verified_inputs()
    return *_partition(test), test
