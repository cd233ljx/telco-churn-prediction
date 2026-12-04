"""Reproduce two development-only baselines and check the archived matrix.

From the repository root run: python -m experiments.verify_development
No saved estimator or holdout data is loaded.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from src.data import load_dev
from src.models import build_pipeline, conditions, grid
from src.provenance import DEV, LOG, ROOT, digest, provenance, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(report):
    X, y, original_rows, folds = load_dev()
    design = {c["id"]: c for c in conditions()}
    selection = json.loads((DEV / "selection.json").read_text(encoding="utf-8"))
    targets = [selection["winner"], "LR_F1_W0_T0"]
    require(targets[0] == "XGB_F0_W0_T0", "Expected the reviewed XGBoost T0 condition")
    converters = {"fold_metrics": {"ap": float}, "oof_predictions": {"p_positive": float}}
    tables = {stem: pd.read_csv(DEV / f"{stem}.csv", converters=converters.get(stem)) for stem in
              ("cv_summary", "fold_metrics", "search_results", "oof_predictions")}
    cv, metrics, search, oof = tables.values()
    report["input_sha256"] = {n: digest(DEV / f"{n}.csv") for n in tables}
    report["selection_sha256"] = digest(DEV / "selection.json")
    require(len(design) == len(cv) == 19 and set(cv.id) == set(design), "Incomplete design")
    require(len(folds) == 5 and len(y) == 5634, "Unexpected development folds")
    index = pd.MultiIndex.from_product([sorted(design), range(1, 6)], names=["id", "fold"])
    m = metrics.set_index(["id", "fold"]).sort_index()
    require(m.index.equals(index), "Expected all 95 outer fold metrics, exactly once")
    require(set(oof.id) == set(design), "Incomplete OOF condition list")
    fold_for_pos = np.zeros(len(y), dtype=int)
    for i, (_, valid) in enumerate(folds, 1):
        fold_for_pos[valid] = i
    for ident, group in oof.groupby("id"):
        by_pos = group.sort_values("dev_pos")
        require(np.array_equal(by_pos.dev_pos, np.arange(len(y)))
                and np.array_equal(by_pos.raw_index, original_rows)
                and np.array_equal(by_pos.y_true, y)
                and np.array_equal(by_pos.fold, fold_for_pos), f"Misaligned OOF rows for {ident}")
    expected_keys = {(c["id"], i) for c in design.values() if c["tuning"] == "T1" for i in range(1, 6)}
    observed_keys = set(search.groupby(["id", "fold"]).groups)
    require(observed_keys == expected_keys, "Unexpected subset of outer searches")
    expected_count = 0
    for (ident, fold), group in search.groupby(["id", "fold"]):
        expected = list(ParameterGrid(grid(design[ident])))
        actual = group.sort_values("candidate").params.map(json.loads).tolist()
        require(actual == expected, f"Incomplete or misordered grid for {ident}, fold {fold}")
        expected_count += len(expected)
    require(len(search) == expected_count, "Wrong number of search records")
    require(expected_count == 360, "Grid differs from planned 360 condition/fold/candidate rows")
    inner_scores = search[[f"split{i}_test_score" for i in range(3)]].to_numpy()
    require(np.isfinite(inner_scores).all() and np.allclose(inner_scores.mean(axis=1),
            search.mean_test_score, rtol=0, atol=1e-12), "Missing or inconsistent inner-fold scores")
    report["matrix"] = {"conditions": len(cv), "fold_metrics": len(m), "oof_rows": len(oof),
                        "outer_searches": len(expected_keys), "search_rows": len(search),
                        "inner_fold_scores": inner_scores.size}
    holdout = ROOT / "outputs" / "test"
    require(holdout.is_dir(), "Test directory missing")
    report["test_directory_empty"] = not any(holdout.iterdir())
    require(report["test_directory_empty"], "Test directory contains entries")
    records = []
    report["fold_comparisons"] = records
    # scipy/sklearn operations use the same one-native-thread setting as the CV workers.
    with threadpool_limits(limits=1):
        for ident in targets:
            c = design[ident]
            require(c["tuning"] == "T0", "Verification must not trigger hyperparameter search")
            reference = oof[oof.id == ident].set_index("dev_pos")
            for i, (training, valid) in enumerate(folds, 1):
                # Fit from a fresh pipeline on the original outer training subset.
                fresh = build_pipeline(c).fit(X.iloc[training], y.iloc[training])
                positive = np.where(np.asarray(fresh.classes_) == 1)[0].item()
                p = fresh.predict_proba(X.iloc[valid])[:, positive]
                probability_gap = float(np.max(np.abs(reference.loc[valid].p_positive.to_numpy() - p)))
                ap = float(average_precision_score(y.iloc[valid], p))
                ap_gap = abs(float(m.loc[(ident, i), "ap"]) - ap)
                records.append({"id": ident, "fold": i, "n_train": len(training), "n_valid": len(valid),
                                "reproduced_ap": ap, "published_ap": float(m.loc[(ident, i), "ap"]),
                                "abs_ap_difference": ap_gap, "max_abs_probability_difference": probability_gap})
    report["max_abs_probability_difference"] = max(r["max_abs_probability_difference"] for r in records)
    report["max_abs_ap_difference"] = max(r["abs_ap_difference"] for r in records)
    require(report["max_abs_probability_difference"] <= report["absolute_tolerance"]
            and report["max_abs_ap_difference"] <= report["absolute_tolerance"],
            "Refitted probabilities or AP differ beyond tolerance")


def main():
    report = {"state": "started", "absolute_tolerance": 1e-12,
              "script_sha256": digest(Path(__file__)), "provenance": provenance()}
    try:
        check(report)
        report["state"] = "passed"
    except Exception as exc:
        report.update(state="failed", error=repr(exc))
        raise
    finally:
        report["ended_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(LOG / "independent_check.json", report)
    print(json.dumps({k: report[k] for k in ("state", "matrix", "test_directory_empty",
                              "max_abs_probability_difference", "max_abs_ap_difference")}, indent=2))


if __name__ == "__main__":
    main()
