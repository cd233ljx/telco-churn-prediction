"""Derive and verify a reviewable lock from completed development evidence."""
import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .develop import _summarize, _verify
from .models import PROTOCOL, conditions
from .provenance import DEV, ROOT, digest, write_json

LOCK = DEV / "selection.json"
TABLES = ["fold_metrics.csv", "cv_summary.csv", "oof_predictions.csv", "search_results.csv",
          "run_metadata.json"]
TRAINING_MODULES = ["data.py", "develop.py", "models.py", "metrics.py"]
RULE = ["within 0.005 of highest non-Dummy mean outer AP (inclusive)",
        "LR, CART, KNN, RF, XGB (or declared GB)",
        "F0 before F1", "W0 before W1", "T0 before T1", "higher mean recall",
        "higher mean F1", "stable condition ID ascending"]

def choose(summary):
    fields = ["id", "model", "features", "weight", "tuning", "n_folds",
              "ap_mean", "ap_std", "recall_mean", "f1_mean"]
    table = summary[fields].copy()
    matrix = {c["id"]: c for c in conditions()}
    if set(table.id) != set(matrix) or len(table) != len(matrix) or not table.n_folds.eq(5).all():
        raise ValueError("Expected exactly five folds for each of 19 conditions")
    if not np.isfinite(table.select_dtypes("number")).all().all():
        raise ValueError("Non-finite development summary")
    for r in table.to_dict("records"):
        if any(r[k] != matrix[r["id"]][k] for k in ["model","features","weight","tuning"]):
            raise ValueError("Condition ID does not match configuration")
    order = {"LR":0, "CART":1, "KNN":2, "RF":3, "XGB":4, "GB":4}
    best = float(table.loc[table.model.ne("Dummy"), "ap_mean"].max())
    floor = best - PROTOCOL["ap_tolerance"]
    table["gap_to_best"] = best - table.ap_mean
    table["eligible"] = table.model.ne("Dummy") & table.ap_mean.ge(floor)
    short = table[table.eligible].assign(rank=lambda d:d.model.map(order)).sort_values(
        ["rank","features","weight","tuning","recall_mean","f1_mean","id"],
        ascending=[True,True,True,True,False,False,True])
    return {"winner": str(short.iloc[0].id), "best_mean_ap": best, "minimum_eligible_ap": floor,
            "threshold": PROTOCOL["threshold"], "ap_tolerance": PROTOCOL["ap_tolerance"],
            "rule": RULE, "eligible_in_preference_order": short.id.tolist(),
            "candidates": table.sort_values("id").to_dict("records")}

def _read(name):
    return pd.read_csv(DEV/name, float_precision="round_trip")

def _verified_training_environment():
    meta = json.loads((DEV/"run_metadata.json").read_text(encoding="utf-8"))
    sources = data.validate_sources()
    config_sha = digest(ROOT/"configs/protocol.json")
    if meta["state"] != "completed" or any(meta[k]!=v for k,v in sources.items()) or meta["config_sha256"] != config_sha:
        raise ValueError("Development metadata does not match verified inputs")
    for name in TRAINING_MODULES:
        # Git may normalize CRLF on checkout. Accept either serialization of identical lines.
        raw = (ROOT/"src"/name).read_bytes().replace(b"\r\n",b"\n")
        if digest(ROOT/"src"/name) != meta["source_sha256"][name] and meta["source_sha256"][name] not in {hashlib.sha256(b).hexdigest() for b in (raw,raw.replace(b"\n",b"\r\n"))}:
            raise ValueError(f"Training code changed since development: {name}")
    from importlib.metadata import version
    if any(version(k) != v for k,v in meta["packages"].items() if v is not None):
        raise ValueError("Package versions differ from the development environment")
    return {"config_sha256":config_sha, **sources, "training_commit":meta["git_commit"]}

def _pipeline_hashes(winner, folds):
    result = {}
    for path in folds.loc[folds.id.eq(winner),"pipeline_path"]:
        p = (ROOT/path).resolve()
        if not p.is_relative_to((DEV/"runs").resolve()):
            raise ValueError("Unexpected pipeline location")
        result[path] = digest(p)
    if len(result) != 5:
        raise ValueError("Missing selected outer estimator")
    return result

def lock():
    metadata = _verified_training_environment()
    summary, folds = _read("cv_summary.csv"), _read("fold_metrics.csv")
    _, y, inds, splits = data.load_dev()
    _verify(conditions(),splits,inds,y,folds,_read("oof_predictions.csv"),_read("search_results.csv"))
    pd.testing.assert_frame_equal(_summarize(folds).sort_values("id").reset_index(drop=True),
                                  summary.sort_values("id").reset_index(drop=True),rtol=1e-13,atol=1e-13)
    decision = choose(summary)
    record = {**metadata, **decision, "schema":1, "selection_set":"development outer validation only",
              "created_utc":datetime.now(timezone.utc).isoformat(), "test_evaluated_at_lock":False,
              "evidence_sha256":{n:digest(DEV/n) for n in TABLES},
              "pipeline_sha256":_pipeline_hashes(decision["winner"],folds)}
    if LOCK.exists():
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        if all(old.get(k)==v for k,v in record.items() if k!="created_utc"):
            return old
        raise FileExistsError("A different selection exists. Archive the prior development run and lock before relocking.")
    write_json(LOCK,record)
    print("Locked",record["winner"],"SHA-256",digest(LOCK))
    return record

def current():
    if not LOCK.is_file():
        raise PermissionError("No development selection has been locked")
    record = json.loads(LOCK.read_text(encoding="utf-8"))
    checks = _verified_training_environment()
    checks.update(choose(_read("cv_summary.csv")))
    checks["evidence_sha256"] = {n:digest(DEV/n) for n in TABLES}
    checks["pipeline_sha256"] = _pipeline_hashes(checks["winner"],_read("fold_metrics.csv"))
    if any(record.get(k) != v for k,v in checks.items()):
        raise PermissionError("Selection does not match current inputs, decision rule, or evidence")
    return record

def verify_review(approved_digest):
    if not LOCK.is_file() or not isinstance(approved_digest,str) or not secrets.compare_digest(digest(LOCK),approved_digest):
        raise PermissionError("Review and explicitly supply the SHA-256 of the locked selection")
    return current()
