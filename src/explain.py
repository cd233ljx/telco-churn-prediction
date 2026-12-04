"""Validation-fold permutation importance and prespecified anonymous OOF cases."""
import hashlib
import io

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from . import data, plots
from .metrics import positive_probability
from .provenance import DEV, ROOT, digest, write_json

OUT = ROOT / "outputs/explain"
N_REPEATS = 10
SEED = 42


def _load_pipeline(relative, trusted):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to((DEV / "runs").resolve()) or relative not in trusted:
        raise ValueError("Unrecognized development pipeline path")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != trusted[relative]:
        raise ValueError(f"Locked pipeline SHA-256 mismatch: {relative}")
    return joblib.load(io.BytesIO(blob))


def _score(estimator, X, y):
    return float(average_precision_score(y, positive_probability(estimator, X)))


def _check_oof(pipeline, X, y, valid, rows, recorded_ap):
    expected = rows.set_index("dev_pos").sort_index()
    if not np.array_equal(expected.index.to_numpy(), np.sort(valid)):
        raise ValueError("OOF positions do not match the fixed validation fold")
    expected = expected.loc[valid]
    p = positive_probability(pipeline, X)
    if (not np.array_equal(expected.y_true.to_numpy(), y.to_numpy())
            or not np.allclose(expected.p_positive.to_numpy(), p, rtol=0, atol=1e-12)):
        raise ValueError("Restored pipeline does not reproduce development OOF predictions")
    baseline = float(average_precision_score(y, p))
    if not np.isclose(recorded_ap, baseline, rtol=0, atol=1e-12):
        raise ValueError("Restored pipeline does not reproduce development fold AP")
    return baseline


def _cases(oof, X, threshold):
    """Closest to own observed-class median; deterministic dev-position tie break."""
    out = []
    for target, key in [(0, "A"), (1, "B")]:
        pool = oof[oof.y_true == target].copy()
        median = pool.p_positive.median()
        pick = pool.assign(distance=(pool.p_positive - median).abs()).sort_values(
            ["distance", "dev_pos"]).iloc[0]
        pos = int(pick.dev_pos)
        pred = int(pick.p_positive >= threshold)
        out.append(dict(case=key, outer_fold=int(pick.fold), y_true=target,
                        p_positive=pick.p_positive, threshold=threshold, y_pred=pred,
                        observed_class_median=median, contract=X.at[pos, "Contract"],
                        tenure_band=pd.cut([X.at[pos, "tenure"]], [-1, 6, 12, 24, np.inf],
                                           labels=["0–6", "7–12", "13–24", "25+"])[0]))
    return pd.DataFrame(out)


def _aggregate(detail):
    group = detail.groupby(["id", "fold", "feature"], sort=True)
    by_fold = group.agg(baseline_ap=("baseline_ap", "first"), ap_drop_mean=("ap_drop", "mean"),
                        ap_drop_repeat_sd=("ap_drop", "std"), repeats=("repeat", "size")).reset_index()
    summary = by_fold.groupby(["id", "feature"], sort=True).agg(
        mean_ap_drop=("ap_drop_mean", "mean"), between_fold_sd=("ap_drop_mean", "std"),
        folds=("fold", "size")).reset_index().sort_values(["mean_ap_drop", "feature"], ascending=[False, True])
    return by_fold, summary


def _plot(summary):
    with plt.rc_context(plots.STYLES):
        fig, ax = plt.subplots(figsize=(7.9, 6.6), layout="constrained")
        ranks = np.arange(len(summary))
        ax.axvline(0, color="0.4", lw=.9)
        ax.errorbar(summary.mean_ap_drop, ranks, xerr=summary.between_fold_sd, fmt="o",
                    color=plots.BLUE, capsize=3, ms=4.5, linewidth=1.35)
        ax.set(yticks=ranks, yticklabels=summary.feature, xlabel="Decrease in AP (mean ± 1 SD across outer folds)",
               title=f"E4  |  Development permutation importance · {summary.id.iat[0]}")
        ax.grid(axis="x", alpha=.2)
        ax.invert_yaxis()
        path = ROOT / "outputs/figures/e4_permutation_importance.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=320, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def run():
    from .selection import current
    selection = current()
    winner = selection["winner"]
    threshold = selection["threshold"]
    X, y, _, folds = data.load_dev()
    metrics = pd.read_csv(DEV / "fold_metrics.csv")
    metrics = metrics.loc[metrics.id == winner].set_index("fold")
    oof = pd.read_csv(DEV / "oof_predictions.csv", float_precision="round_trip")
    oof = oof.loc[oof.id == winner]
    detail = []
    with threadpool_limits(limits=1):
        for fold, (_, valid) in enumerate(folds, 1):
            pipe = _load_pipeline(metrics.at[fold, "pipeline_path"], selection["pipeline_sha256"])
            X_v, y_v = X.iloc[valid], y.iloc[valid]
            baseline = _check_oof(pipe, X_v, y_v, valid, oof[oof.fold == fold], metrics.at[fold, "ap"])
            pi = permutation_importance(pipe, X_v, y_v, scoring=_score, n_repeats=N_REPEATS,
                                        random_state=SEED, n_jobs=1)
            for feature, drops in zip(X_v.columns, pi.importances, strict=True):
                detail.extend(dict(id=winner, fold=fold, feature=feature, repeat=j, baseline_ap=baseline,
                                   permuted_ap=baseline-d, ap_drop=d) for j, d in enumerate(drops, 1))
    detail = pd.DataFrame(detail)
    if len(detail) != 950 or not np.isfinite(detail.ap_drop).all():
        raise ValueError("Expected 5 × 19 × 10 valid permutation measurements")
    by_fold, summary = _aggregate(detail)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [("permutation_repeats", detail), ("permutation_by_fold", by_fold),
                        ("permutation_importance", summary), ("anonymous_cases", _cases(oof, X, threshold))]:
        frame.to_csv(OUT / f"{name}.csv", encoding="utf-8-sig", index=False)
    write_json(OUT / "explanation_metadata.json",
               {"selected_condition": winner, "selection_sha256": digest(DEV / "selection.json"),
                "positive_class": 1, "threshold": threshold, "repeats_per_feature_per_fold": N_REPEATS,
                "seed": SEED, "folds": 5, "score": "average precision from positive-class probability",
                "aggregation": "mean of five fold means; between_fold_sd is sample SD of those five means",
                "scope": "Raw columns are permuted on outer validation folds and passed through the frozen pipeline. "
                         "Negative values are retained. Dependencies between features can share or mask importance. "
                         "Importance describes predictive reliance, not causality.",
                "case_method": "One per observed development class, nearest its OOF score median. "
                               "Ties resolved by smallest development position. No IDs or row indices exported."})
    _plot(summary)
    plots.run()
