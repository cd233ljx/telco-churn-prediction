"""Single authorized holdout evaluation. Importing this module never reads held-out rows."""
from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from .data import load_dev, load_holdout
from .develop import _clean
from .metrics import positive_probability, scores
from .models import build_pipeline, conditions, grid
from .provenance import ROOT, digest, provenance, write_json


TEST_DIR = ROOT / "outputs" / "test"
THRESHOLD = 0.5


def verify_review(approved_digest):
    from .selection import verify_review as verify
    return verify(approved_digest)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _lock_all(X, y, folds, matrix, out):
    """Train and persist *all* pre-specified pipelines before opening the holdout."""
    locked = {}
    searches = []
    model_dir = out / "pipelines"
    model_dir.mkdir()
    for c in matrix:
        ident = c["id"]
        estimator = build_pipeline(c)
        params, best_ap = {}, None
        if c["tuning"] == "T1":
            search = GridSearchCV(estimator, grid(c), cv=folds, scoring="average_precision",
                                  refit=True, error_score="raise", return_train_score=False, n_jobs=1)
            search.fit(X, y)
            estimator = search.best_estimator_
            params = search.best_params_
            best_ap = float(search.best_score_)
            table = pd.DataFrame(search.cv_results_)
            table["params"] = table.params.map(lambda p: json.dumps(_clean(p), sort_keys=True))
            table.insert(0, "id", ident)
            table.insert(1, "selected", np.arange(len(table)) == search.best_index_)
            searches.append(table)
        elif c["tuning"] == "T0":
            estimator.fit(X, y)
        else:
            raise ValueError(f"Unknown tuning condition {ident}")
        path = model_dir / f"{ident}.joblib"
        joblib.dump(estimator, path, compress=1)
        locked[ident] = {"condition": c, "best_params": _clean(params), "dev_cv_best_ap": best_ap,
                         "actual_model_params": _clean(estimator.steps[-1][1].get_params(deep=False)),
                         "pipeline": path.relative_to(out).as_posix(), "pipeline_sha256": digest(path)}
    if searches:
        pd.concat(searches, ignore_index=True).to_csv(out / "final_search_results.csv", index=False,
                                                     encoding="utf-8-sig")
    return locked


def _plot_winner(y, p, counts, winner, out):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig = Figure(figsize=(10.5, 3.55), layout="constrained")
    FigureCanvasAgg(fig)
    roc, pr, cm = fig.subplots(1, 3)
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    roc.plot(fpr, tpr, color="#1f6f77")
    roc.plot([0, 1], [0, 1], ls="--", color="0.55")
    roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    pr.step(recall[::-1], precision[::-1], where="pre", color="#1f6f77")
    pr.axhline(np.mean(y), ls="--", color="0.55")
    pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    values = np.asarray(counts)
    cm.imshow(values, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            cm.text(j, i, str(values[i, j]), ha="center", va="center",
                    color="white" if values[i, j] > values.max() / 2 else "black")
    cm.set(xlabel="Predicted", ylabel="Observed", xticks=[0, 1], yticks=[0, 1],
           title="Confusion matrix")
    fig.suptitle(f"Independent holdout · {winner}")
    fig.savefig(out / "winner_curves_and_confusion.svg", format="svg")


def evaluate_once(approved_digest):
    """A failed or partial attempt keeps its reservation. There is no automatic retry."""
    selection = verify_review(approved_digest)
    winner = selection["winner"]
    out = Path(TEST_DIR)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != ".gitkeep" for p in out.iterdir()):
        raise FileExistsError("Test directory already contains output or an attempt marker")
    matrix = conditions()
    ids = {c["id"] for c in matrix}
    if (len(matrix) != 19 or len(ids) != 19 or winner not in ids
            or any(c["id"] == winner and c["model"] == "Dummy" for c in matrix)):
        raise ValueError("Locked winner or matrix is inconsistent with the protocol")
    # Exclusive creation also resolves concurrent authorization attempts between the checks.
    with (out / "attempt.json").open("x", encoding="utf-8") as f:
        json.dump({"started_utc": _utc(), "approved_selection_sha256": approved_digest}, f)
    meta = {"state": "preparing", "winner": winner, "approved_selection_sha256": approved_digest,
            "started_utc": _utc(), "threshold": THRESHOLD, "holdout_read_started": False}
    metadata_path = out / "test_run_metadata.json"
    try:
        meta.update(provenance())
        write_json(metadata_path, meta)
        X, y, _, folds = load_dev()
        with threadpool_limits(limits=1):
            locked = _lock_all(X, y, folds, matrix, out)
        if set(locked) != ids:
            raise RuntimeError("Some configurations were not locked")
        params_path = out / "final_params.json"
        write_json(params_path, {"winner": winner, "threshold": THRESHOLD,
                                 "approved_selection_sha256": approved_digest, "conditions": locked})
        meta.update(state="locked", locked_utc=_utc(), final_params_sha256=digest(params_path),
                    n_development=len(X), native_threads=1, search_cv="manifest development folds")
        write_json(metadata_path, meta)
        meta.update(state="evaluating", holdout_read_started=True)
        write_json(metadata_path, meta)
        X_test, y_test, raw = load_holdout()
        output_metrics, predictions, matrices = [], [], {}
        with threadpool_limits(limits=1):
            for ident, config in locked.items():
                path = out / config["pipeline"]
                if digest(path) != config["pipeline_sha256"]:
                    raise ValueError(f"Changed model artifact {ident}")
                p = positive_probability(joblib.load(path), X_test)
                m = scores(y_test, p, threshold=THRESHOLD)
                output_metrics.append({"id": ident, "selected_in_development": ident == winner,
                                       "threshold": THRESHOLD, **m})
                matrices[ident] = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
                predictions.append(pd.DataFrame({"id": ident, "raw_index": raw, "y_true": np.asarray(y_test),
                                                 "p_positive": p, "y_pred": (p >= THRESHOLD).astype(int)}))
                if ident == winner:
                    winner_p = p
        pd.DataFrame(output_metrics).to_csv(out / "test_metrics.csv", index=False, encoding="utf-8-sig")
        pd.concat(predictions, ignore_index=True).to_csv(out / "test_predictions.csv", index=False,
                                                         encoding="utf-8-sig")
        write_json(out / "confusion_matrices.json", {"labels": [0, 1], "rows": "observed",
                                                     "columns": "predicted", "matrices": matrices})
        _plot_winner(y_test, winner_p, matrices[winner], winner, out)
        meta.update(state="complete", ended_utc=_utc(), n_test=len(y_test), n_conditions=len(locked))
        write_json(metadata_path, meta)
    except BaseException:
        meta.update(state="failed", ended_utc=_utc(), traceback=traceback.format_exc())
        write_json(metadata_path, meta)
        raise
