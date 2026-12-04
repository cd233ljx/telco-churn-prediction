import numpy as np
import pandas as pd
import pytest

from src import selection as s
from src.models import conditions

def fixture():
    return pd.DataFrame([{**c,"ap_mean":.2,"ap_std":.01,"f1_mean":.6,"recall_mean":.7,"n_folds":5}
                         for c in conditions()])

def test_inclusive_tolerance_and_priority():
    df = fixture()
    df.loc[df.model.eq("Dummy"),"ap_mean"]=1.0
    df.loc[df.id.eq("XGB_F0_W0_T1"),"ap_mean"]=.7
    df.loc[df.model.eq("LR"),"ap_mean"]=.7-.005
    assert s.choose(df)["winner"]=="LR_F0_W0_T0"
    df.loc[df.model.eq("LR"),"ap_mean"]=np.nextafter(.7-.005,0.)
    assert s.choose(df)["winner"]=="XGB_F0_W0_T1"

def test_reject_missing_duplicate_and_config_mismatch():
    df=fixture()
    for bad in [df.iloc[:-1],pd.concat([df,df.iloc[:1]]),df.assign(model="LR")]:
        with pytest.raises(ValueError):
            s.choose(bad)

def test_review_requires_matching_selection(tmp_path,monkeypatch):
    lock=tmp_path/"selection.json"
    monkeypatch.setattr(s,"LOCK",lock)
    with pytest.raises(PermissionError):
        s.verify_review("0"*64)
    lock.write_text("{}")
    with pytest.raises(PermissionError):
        s.verify_review("0"*64)

def test_current_rejects_data_hash_drift(tmp_path,monkeypatch):
    lock=tmp_path/"selection.json"
    df=fixture()
    rec={**s.choose(df),"csv_sha256":"old","evidence_sha256":{},"pipeline_sha256":{}}
    import json
    lock.write_text(json.dumps(rec))
    monkeypatch.setattr(s,"LOCK",lock)
    monkeypatch.setattr(s,"_verified_training_environment",lambda:{"csv_sha256":"different"})
    monkeypatch.setattr(s,"TABLES",[])
    monkeypatch.setattr(s,"_read",lambda name:df)
    monkeypatch.setattr(s,"_pipeline_hashes",lambda *args:{})
    with pytest.raises(PermissionError):
        s.current()
