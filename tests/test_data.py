"""Source integrity and index semantics; these tests do not open the holdout."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src import data


def manifest():
    return json.loads(data.MANIFEST.read_text(encoding="utf-8"))


def test_source_and_manifest_fingerprints():
    hashes = data.validate_sources()
    assert hashes == {"csv_sha256": data.CSV_HASH, "manifest_sha256": data.MANIFEST_HASH}


def test_tampered_csv_rejected(tmp_path, monkeypatch):
    changed = tmp_path / data.CSV.name
    changed.write_bytes(data.CSV.read_bytes() + b"\n")
    monkeypatch.setattr(data, "CSV", changed)
    with pytest.raises(ValueError, match="SHA-256"):
        data.validate_sources()


def test_development_order_and_fold_coverage():
    doc = manifest()
    X, y, indices, folds = data.load_dev()
    assert len(X) == len(y) == 5634 and list(X) == [c for c in data.FIELDS if c not in ("customerID", "Churn")]
    assert isinstance(X.index, pd.RangeIndex) and X.index.equals(y.index)
    assert (y == 1).sum() == 1495
    assert list(indices) == doc["split"]["development_indices"]
    # Independently match four original CSV rows, preserving manifest order.
    picks = [0, 97, 3999, 5633]
    keep = {indices[i] for i in picks}
    rows = pd.read_csv(data.CSV, skiprows=lambda line: line > 0 and line-1 not in keep, dtype=str)
    rows.index = sorted(keep)
    for i in picks:
        raw = rows.loc[indices[i]]
        assert X.loc[i,"Contract"] == raw.Contract and X.loc[i,"MonthlyCharges"] == float(raw.MonthlyCharges)
        assert y[i] == int(raw.Churn == "Yes")
    test = doc["split"]["test_indices"]
    assert set(indices).isdisjoint(test)
    assert set(indices) | set(test) == set(range(7043))
    assert len(folds) == 5
    for tr, va in folds:
        assert set(tr).isdisjoint(va) and len(tr) + len(va) == len(X)
    np.testing.assert_array_equal(np.sort(np.concatenate([va for _, va in folds])), np.arange(len(X)))


@pytest.mark.parametrize("bad", ["duplicate", "overlap", "outer-overlap", "repeated-fold", "out-of-range", "boolean"])
def test_corrupt_splits_rejected(bad):
    doc = manifest()
    split, folds = doc["split"], doc["cv"]["folds"]
    if bad == "duplicate":
        split["development_indices"][1] = split["development_indices"][0]
    elif bad == "overlap":
        split["test_indices"][0] = split["development_indices"][0]
    elif bad == "outer-overlap":
        folds[0]["validation_positions"][0] = folds[0]["train_positions"][0]
    elif bad == "repeated-fold":
        folds[1] = dict(copy.deepcopy(folds[0]), fold=2)
    elif bad == "out-of-range":
        folds[0]["validation_positions"][0] = 5634
    else:
        split["test_indices"][0] = False
    with pytest.raises(ValueError):
        data.validate_indices(doc)


def test_labels_are_strict_and_positive_is_churn():
    assert list(data.map_labels(pd.Series(["Yes", "No", "No", "Yes"]))) == [1, 0, 0, 1]
    for token in ["", None, "Y", 1]:
        with pytest.raises(ValueError):
            data.map_labels(pd.Series(["No", token]))


def test_dev_loader_never_parses_holdout_records(monkeypatch):
    forbidden = set(manifest()["split"]["test_indices"])
    read = pd.read_csv
    def checked_read(*args, **kwargs):
        skip = kwargs["skiprows"]
        assert not skip(0)
        assert all(skip(i + 1) for i in forbidden)
        return read(*args, **kwargs)
    monkeypatch.setattr(pd, "read_csv", checked_read)
    data.load_dev()


def test_full_source_quality_margins(tmp_path, monkeypatch):
    from src import audit
    monkeypatch.setattr(audit, "OUT", tmp_path)
    observed = audit._margin_audit()
    assert (observed["rows"], observed["columns"], observed["unique_customers"]) == (7043, 21, 7043)
    assert observed["duplicate_rows"] == 0
    assert observed["label_counts"] == {"Yes": 1869, "No": 5174}
    assert observed["blank_total_charges_at_tenure_zero"] == observed["all_blank_cells"] == 11
