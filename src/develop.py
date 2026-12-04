"""Fixed outer-fold development experiments. This module has no holdout API."""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold
from threadpoolctl import threadpool_limits

from .data import load_dev
from .metrics import positive_probability, scores
from .models import build_pipeline, conditions, grid


ROOT = Path(__file__).resolve().parents[1]
METRICS = ["ap", "accuracy", "precision", "recall", "f1", "roc_auc"]
COUNTS = ["tn", "fp", "fn", "tp"]
KEYS = ["id", "model", "features", "weight", "tuning"]
SEED = 42
THRESHOLD = 0.5


def _clean(value):
    """Make estimator parameters portable JSON, preserving non-finite sentinels."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _json(value):
    return json.dumps(_clean(value), ensure_ascii=False, sort_keys=True, allow_nan=False)


def _fit_fold(condition, fold, train, valid, X, y, raw_indices, run_dir, root):
    """Fit exactly one outer training fold, then predict its untouched validation rows."""
    X_train, y_train = X.iloc[train], y.iloc[train]
    X_valid, y_valid = X.iloc[valid], y.iloc[valid]
    model = build_pipeline(condition)
    key = {k: condition[k] for k in KEYS}
    inner_rows = None
    best_params = {}
    best_inner_ap = None
    with threadpool_limits(limits=1):
        if condition["tuning"] == "T1":
            search = GridSearchCV(
                model, param_grid=grid(condition), scoring="average_precision",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
                refit=True, n_jobs=1, error_score="raise", return_train_score=False,
            )
            start = time.perf_counter()
            search.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            model = search.best_estimator_
            best_params = search.best_params_
            best_inner_ap = float(search.best_score_)
            inner_rows = pd.DataFrame(search.cv_results_)
            inner_rows["params"] = inner_rows["params"].map(_json)
            inner_rows.insert(0, "candidate", np.arange(len(inner_rows)))
            inner_rows.insert(0, "selected", inner_rows.candidate == search.best_index_)
            inner_rows.insert(0, "fold", fold)
            inner_rows.insert(0, "id", key["id"])
        elif condition["tuning"] == "T0":
            start = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
        else:
            raise ValueError(f"Unknown tuning mode {condition['tuning']}")
        p = positive_probability(model, X_valid)
        metric = scores(y_valid, p, threshold=THRESHOLD)

    dest = run_dir / "pipelines" / key["id"] / f"fold_{fold}.joblib"
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, dest, compress=1)
    metric = {**key, "fold": fold, "n_train": len(train), "n_valid": len(valid),
              **metric, "threshold": THRESHOLD, "fit_seconds": fit_seconds,
              "best_params": _json(best_params), "best_inner_ap": best_inner_ap,
              "actual_model_params": _json(model.steps[-1][1].get_params(deep=False)),
              "pipeline_path": dest.relative_to(root).as_posix()}
    oof = pd.DataFrame({"id": key["id"], "fold": fold, "dev_pos": valid,
                        "raw_index": np.asarray(raw_indices)[valid], "y_true": y_valid.to_numpy(),
                        "p_positive": p, "y_pred": (p >= THRESHOLD).astype(int)})
    return metric, oof, inner_rows


def _verify(matrix, folds, raw_indices, y, metrics, oof, searches):
    """Fail closed on mixed conditions, wrong index spaces, or incomplete results."""
    ids = {c["id"] for c in matrix}
    if set(metrics.id) != ids or set(oof.id) != ids:
        raise ValueError("Missing or extra condition in outer metrics / OOF")
    if set(searches.id) != {c["id"] for c in matrix if c["tuning"] == "T1"}:
        raise ValueError("Missing or extra tuned condition in search results")
    expected_folds = np.zeros(len(y), dtype=int)
    for fold, (_, valid) in enumerate(folds, 1):
        if (expected_folds[valid] != 0).any():
            raise ValueError("Overlapping outer validation folds")
        expected_folds[valid] = fold
    if (expected_folds == 0).any():
        raise ValueError("Incomplete outer validation coverage")
    for c in matrix:
        ident = c["id"]
        o = oof[oof.id == ident].sort_values("dev_pos")
        m = metrics[metrics.id == ident].sort_values("fold")
        if (not np.array_equal(o.dev_pos, np.arange(len(y)))
                or not np.array_equal(o.raw_index, raw_indices)
                or not np.array_equal(o.y_true, y)
                or not np.array_equal(o.fold, expected_folds)
                or not np.array_equal(m.fold, np.arange(1, len(folds) + 1))):
            raise ValueError(f"{ident}: outer membership or OOF alignment mismatch")
        if not (np.isfinite(o.p_positive).all() and o.p_positive.between(0, 1).all()
                and np.array_equal(o.y_pred, (o.p_positive >= THRESHOLD).astype(int))):
            raise ValueError(f"{ident}: invalid prediction or threshold")
        if not np.isfinite(m[METRICS + ["fit_seconds"]].to_numpy()).all():
            raise ValueError(f"{ident}: invalid metrics")
        for i, (train, valid) in enumerate(folds, 1):
            row = m.iloc[i - 1]
            if row.n_train != len(train) or row.n_valid != len(valid):
                raise ValueError(f"{ident} fold {i}: invalid sample counts")
            pred = o[o.fold == i]
            recomputed = scores(pred.y_true, pred.p_positive, threshold=THRESHOLD)
            for col in METRICS + COUNTS:
                if not np.isclose(recomputed[col], row[col], rtol=0, atol=1e-12):
                    raise ValueError(f"{ident} fold {i}: OOF / fold {col} mismatch")
            if c["tuning"] == "T1":
                s = searches[(searches.id == ident) & (searches.fold == i)]
                params = [_json(v) for v in ParameterGrid(grid(c))]
                if (s.sort_values("candidate").params.tolist() != params
                        or s.selected.sum() != 1
                        or s.loc[s.selected, "params"].iloc[0] != row.best_params
                        or s.loc[s.selected, "rank_test_score"].iloc[0] != 1
                        or not np.isfinite(s[[f"split{i}_test_score" for i in range(3)]]).all().all()):
                    raise ValueError(f"{ident} fold {i}: incomplete or inconsistent search")


def _summarize(metrics):
    grp = metrics.groupby(KEYS, sort=True)
    summary = grp[METRICS + ["fit_seconds"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    for col in COUNTS:
        summary[f"{col}_sum"] = grp[col].sum()
    summary["n_folds"] = grp.size()
    return summary.reset_index()


def run(jobs=1):
    """Run all 19 conditions. Workers each own one fold and one native thread."""
    if not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    X, y, raw_indices, folds = load_dev()
    matrix = conditions()
    if len(matrix) != 19 or len({c["id"] for c in matrix}) != 19 or len(folds) != 5:
        raise ValueError("Expected 19 unique conditions and five fixed outer folds")
    # Start the longest grids first so quick jobs can fill gaps near completion.
    scheduled = sorted(matrix, key=lambda c: (c["model"] == "RF" and c["tuning"] == "T1",
                                              c["tuning"] == "T1", c["model"] == "RF"),
                       reverse=True)
    out = ROOT / "outputs" / "development"
    t = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out / "runs" / f"{t}_{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "progress.jsonl"
    all_metrics, all_oof, all_search = [], [], []

    def log(event, **kw):
        with log_path.open("a", encoding="utf-8") as f:
            f.write(_json({"utc": datetime.now(timezone.utc).isoformat(), "event": event, **kw}) + "\n")

    log("start", jobs=jobs, inner_jobs=1, native_threads_per_worker=1, n_conditions=len(matrix),
        n_folds=len(folds), seed=SEED)
    try:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=jobs, max_nbytes=None, batch_size=1, return_as="generator_unordered")(
                delayed(_fit_fold)(c, fold, train, valid, X, y, raw_indices, run_dir, ROOT)
                for c in scheduled for fold, (train, valid) in enumerate(folds, 1))
            for metric, oof, inner in results:
                all_metrics.append(metric)
                all_oof.append(oof)
                if inner is not None:
                    all_search.append(inner)
                log("fold_completed", id=metric["id"], fold=metric["fold"], ap=metric["ap"],
                    fit_seconds=metric["fit_seconds"], completed=len(all_metrics))
                print(f"[{len(all_metrics):2d}/95] {metric['id']} fold {metric['fold']} "
                      f"AP={metric['ap']:.6f} fit={metric['fit_seconds']:.1f}s", flush=True)
        metrics = pd.DataFrame(all_metrics).sort_values(["id", "fold"])
        oof = pd.concat(all_oof, ignore_index=True).sort_values(["id", "dev_pos"])
        searches = pd.concat(all_search, ignore_index=True).sort_values(["id", "fold", "candidate"])
        _verify(matrix, folds, raw_indices, y, metrics, oof, searches)
        summary = _summarize(metrics)
        for name, df in (("fold_metrics", metrics), ("cv_summary", summary),
                         ("oof_predictions", oof), ("search_results", searches)):
            pending = run_dir / (name + ".tmp")
            df.to_csv(pending, index=False, encoding="utf-8-sig")
            os.replace(pending, out / (name + ".csv"))
        log("complete", metrics=len(metrics), predictions=len(oof), search_rows=len(searches))
        return summary
    except Exception:
        log("failed", traceback=traceback.format_exc())
        raise
