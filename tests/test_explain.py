import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score
from src import explain


def test_locked_pipeline_checked_before_deserialization(tmp_path, monkeypatch):
    dev = tmp_path / "outputs/development"
    path = dev / "runs/r1/pipe.joblib"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"changed")
    rel = path.relative_to(tmp_path).as_posix()
    monkeypatch.setattr(explain, "ROOT", tmp_path)
    monkeypatch.setattr(explain, "DEV", dev)
    monkeypatch.setattr(explain.joblib, "load", lambda *_: pytest.fail("Attempted deserialization"))
    with pytest.raises(ValueError, match="SHA-256"):
        explain._load_pipeline(rel, {rel: hashlib.sha256(b"locked").hexdigest()})
    with pytest.raises(ValueError, match="path"):
        explain._load_pipeline(rel, {})
    with pytest.raises(ValueError, match="path"):
        explain._load_pipeline("outside.joblib", {"outside.joblib": ""})


def test_reproduced_oof_order_and_probability_checks():
    X = pd.DataFrame({"feature": [0, 1, 2]})
    y = pd.Series([0, 0, 1])
    model = DummyClassifier(strategy="prior").fit(X, y)
    rows = pd.DataFrame({"dev_pos": [7, 0, 1], "p_positive": [1/3]*3, "y_true": y})
    score = explain._check_oof(model, X, y, [7, 0, 1], rows.iloc[::-1], 1/3)
    assert score == average_precision_score(y, [1/3]*3)
    rows.at[0, "p_positive"] = .7
    with pytest.raises(ValueError, match="OOF predictions"):
        explain._check_oof(model, X, y, [7, 0, 1], rows, 1/3)
    with pytest.raises(ValueError, match="positions"):
        explain._check_oof(model, X, y, [17, 0, 1], rows, 1/3)


def test_fold_sd_and_signed_mean():
    detail = pd.DataFrame({"id": "LR", "fold": [1, 1, 2, 2], "feature": "tenure",
                           "repeat": [1, 2, 1, 2], "baseline_ap": .6,
                           "ap_drop": [-.1, -.3, .1, .1]})
    by_fold, summary = explain._aggregate(detail)
    np.testing.assert_allclose(by_fold.ap_drop_mean, [-.2, .1])
    assert summary.mean_ap_drop.iat[0] == pytest.approx(-.05)
    assert summary.between_fold_sd.iat[0] == pytest.approx(np.std([-.2, .1], ddof=1))


def test_anonymous_cases_pick_typical_scores_deterministically():
    X = pd.DataFrame({"Contract": list("abcdef"), "tenure": [0, 6, 7, 12, 24, 25]})
    df = pd.DataFrame({"y_true": [1, 1, 1, 0, 0, 0], "p_positive": [.5, .5, .7, .3, .1, .2],
                       "fold": 1, "dev_pos": np.arange(6), "customerID": "PRIVATE", "raw_index": 99})
    cases = explain._cases(df.iloc[::-1], X, .5)
    assert cases.contract.tolist() == ["f", "a"]
    assert cases.y_pred.tolist() == [0, 1]
    assert {"customerID", "raw_index", "dev_pos"}.isdisjoint(cases.columns)
