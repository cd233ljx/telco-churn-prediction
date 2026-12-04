"""Isolated gate tests. No fixture opens a project data file or test command."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src import holdout as h


def denied(*_):
    pytest.fail("An unapproved data source was called")


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(h, "TEST_DIR", tmp_path / "simulated_evaluation")
    monkeypatch.setattr(h, "load_dev", denied)
    monkeypatch.setattr(h, "load_holdout", denied)
    monkeypatch.setattr(h, "provenance", lambda: {"seed": 42, "environment": "simulation"})
    monkeypatch.setattr(h, "verify_review", denied)
    monkeypatch.setattr(h, "_plot_winner", lambda *args: None)


def test_no_data_or_marker_when_review_fails(monkeypatch):
    def invalid(_):
        raise ValueError("selection not reviewed")
    monkeypatch.setattr(h, "verify_review", invalid)
    with pytest.raises(ValueError, match="reviewed"):
        h.evaluate_once("invalid")
    assert not h.TEST_DIR.exists()


@pytest.mark.parametrize("existing", ["attempt.json", "test_metrics.csv", "partial.tmp"])
def test_existing_attempt_or_result_blocks_training(monkeypatch, existing):
    monkeypatch.setattr(h, "verify_review", lambda _: {"winner": "LR_F0_W0_T0"})
    h.TEST_DIR.mkdir()
    (h.TEST_DIR / existing).touch()
    with pytest.raises(FileExistsError):
        h.evaluate_once("simulated")


def synthetic_inputs(monkeypatch):
    X = pd.DataFrame({"a": np.arange(30), "b": np.sin(np.arange(30))})
    y = pd.Series(np.tile([0, 1], 15))
    folds = list(StratifiedKFold(5, shuffle=True, random_state=12).split(X, y))
    matrix = [dict(id=f"sim_{i}", model="LR", weight="W0", features="F0",
                   tuning="T1" if i == 18 else "T0") for i in range(19)]
    monkeypatch.setattr(h, "conditions", lambda: matrix)
    monkeypatch.setattr(h, "verify_review", lambda _: {"winner": "sim_5"})
    monkeypatch.setattr(h, "load_dev", lambda: (X, y, np.arange(len(X)), folds))
    monkeypatch.setattr(h, "build_pipeline", lambda c: Pipeline([("model", LogisticRegression())]))
    monkeypatch.setattr(h, "grid", lambda c: {"model__C": [1.0, 2.0]})
    return X, y


def test_all_parameters_precede_single_simulated_read(monkeypatch):
    X, y = synthetic_inputs(monkeypatch)
    reads = []

    def simulated_rows():
        locked = json.loads((h.TEST_DIR / "final_params.json").read_text(encoding="utf-8"))
        records = locked["conditions"]
        assert locked["winner"] == "sim_5" and locked["threshold"] == 0.5
        assert len(records) == 19 and "model__C" in records["sim_18"]["best_params"]
        assert all(h.digest(h.TEST_DIR / r["pipeline"]) == r["pipeline_sha256"] for r in records.values())
        results = pd.read_csv(h.TEST_DIR / "final_search_results.csv")
        assert len(results) == 2 and all(f"split{i}_test_score" in results for i in range(5))
        reads.append(1)
        return X.iloc[:4], y.iloc[:4], np.arange(500, 504)

    monkeypatch.setattr(h, "load_holdout", simulated_rows)
    h.evaluate_once("simulated")
    assert reads == [1]
    metrics = pd.read_csv(h.TEST_DIR / "test_metrics.csv")
    assert len(metrics) == 19 and metrics.loc[metrics.selected_in_development, "id"].tolist() == ["sim_5"]
    assert len(pd.read_csv(h.TEST_DIR / "test_predictions.csv")) == 19 * 4
    meta = json.loads((h.TEST_DIR / "test_run_metadata.json").read_text(encoding="utf-8"))
    assert meta["state"] == "complete" and meta["holdout_read_started"] is True
    with pytest.raises(FileExistsError):
        h.evaluate_once("simulated")
    assert reads == [1]


def test_partial_training_failure_does_not_open_data_or_allow_retry(monkeypatch):
    synthetic_inputs(monkeypatch)

    def failed(*args):
        raise RuntimeError("simulated fit failed")
    monkeypatch.setattr(h, "_lock_all", failed)
    with pytest.raises(RuntimeError, match="simulated fit failed"):
        h.evaluate_once("simulated")
    meta = json.loads((h.TEST_DIR / "test_run_metadata.json").read_text(encoding="utf-8"))
    assert meta["holdout_read_started"] is False and meta["state"] == "failed"
    with pytest.raises(FileExistsError):
        h.evaluate_once("simulated")
