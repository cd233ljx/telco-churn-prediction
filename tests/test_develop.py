"""Nested CV and artifact integrity checks with synthetic data only."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src import develop as d


class TrackFit(TransformerMixin, BaseEstimator):
    seen = []

    def fit(self, X, y=None):
        type(self).seen.append(tuple(X.index))
        return self

    def transform(self, X):
        return X


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(30, 2)), columns=["a", "b"])
    y = pd.Series(np.tile([0, 1], 15))
    raw = np.arange(30)[::-1] * 7
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2).split(X, y))
    monkeypatch.setattr(d, "build_pipeline", lambda c: Pipeline([
        ("track", TrackFit()), ("model", LogisticRegression(max_iter=2000))]))
    monkeypatch.setattr(d, "grid", lambda c: {"model__C": [0.1, 1]})
    c = dict(id="tiny", model="LR", features="F0", weight="W0", tuning="T1")
    TrackFit.seen.clear()
    return X, y, raw, folds, c, tmp_path


def test_search_only_fits_on_outer_training_rows(tiny):
    X, y, raw, folds, c, tmp = tiny
    tr, va = folds[0]
    row, oof, search = d._fit_fold(c, 1, tr, va, X, y, raw, tmp / "run", tmp)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    expected = [tuple(tr[i]) for i, _ in inner.split(X.iloc[tr], y.iloc[tr])]
    # Two parameter candidates reuse the deterministic inner splits, then refit once.
    assert TrackFit.seen == expected * 2 + [tuple(tr)]
    assert all(set(rows).isdisjoint(va) for rows in TrackFit.seen)
    assert oof.raw_index.tolist() == raw[va].tolist()
    assert search.selected.sum() == 1
    assert (tmp / row["pipeline_path"]).is_file()


def test_fixed_baseline_fits_once(tiny):
    X, y, raw, folds, c, tmp = tiny
    tr, va = folds[0]
    row, _, search = d._fit_fold(dict(c, tuning="T0"), 1, tr, va, X, y, raw, tmp / "run", tmp)
    assert TrackFit.seen == [tuple(tr)]
    assert search is None
    assert row["best_inner_ap"] is None


def test_validate_fold_outputs_and_report_sample_sd(tiny):
    X, y, raw, folds, c, tmp = tiny
    results = [d._fit_fold(c, i, tr, va, X, y, raw, tmp / "run", tmp)
               for i, (tr, va) in enumerate(folds, 1)]
    m = pd.DataFrame([r[0] for r in results])
    o = pd.concat([r[1] for r in results], ignore_index=True)
    s = pd.concat([r[2] for r in results], ignore_index=True)
    d._verify([c], folds, raw, y, m, o, s)
    summary = d._summarize(m).iloc[0]
    assert summary["n_folds"] == len(folds)
    assert summary["ap_mean"] == pytest.approx(np.mean(m.ap))
    assert summary["ap_std"] == pytest.approx(np.std(m.ap, ddof=1))
    assert summary["tp_sum"] == ((o.y_true == 1) & (o.y_pred == 1)).sum()
    with pytest.raises(ValueError, match="alignment"):
        d._verify([c], folds, raw, y, m, o.iloc[1:], s)
    with pytest.raises(ValueError, match="alignment"):
        d._verify([c], folds, raw, y, m, o.assign(raw_index=o.raw_index + 1), s)
    with pytest.raises(ValueError, match="incomplete"):
        d._verify([c], folds, raw, y, m, o, s.iloc[1:])
    with pytest.raises(ValueError, match="mismatch"):
        d._verify([c], folds, raw, y, m.assign(ap=1.5), o, s)
    with pytest.raises(ValueError, match="threshold"):
        d._verify([c], folds, raw, y, m, o.assign(y_pred=1 - o.y_pred), s)
