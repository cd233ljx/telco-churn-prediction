import hashlib

import pytest

from experiments import prepare_data as source


def test_prepare_restores_study_line_endings(tmp_path, monkeypatch):
    target = tmp_path / "data" / "test.csv"
    csv = b"col\r\nvalue\r\n"
    monkeypatch.setattr(source, "CSV_HASH", hashlib.sha256(csv).hexdigest())
    source.prepare(csv.replace(b"\r\n", b"\n"), target)
    assert target.read_bytes() == csv
    with pytest.raises(FileExistsError):
        source.prepare(csv, target)


def test_prepare_rejects_unknown_data(tmp_path):
    target = tmp_path / "test.csv"
    with pytest.raises(ValueError, match="SHA-256"):
        source.prepare(b"other data", target)
    assert not target.exists()
