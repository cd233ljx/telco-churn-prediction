"""Model factory for the preregistered, development-only experiment matrix."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "protocol.json"
PROTOCOL = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
NUMERIC = ("tenure", "MonthlyCharges", "TotalCharges")
SERVICES = ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies")
CATEGORICAL = ("gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
               "MultipleLines", "InternetService", *SERVICES, "Contract",
               "PaperlessBilling", "PaymentMethod")
RAW = (*NUMERIC, *CATEGORICAL)


def conditions():
    """Unique conditions in stable order; an explicit GB fallback is labelled GB."""
    items = deepcopy(PROTOCOL["conditions"])
    backend = PROTOCOL["boosting_backend"]
    if backend not in ("XGB", "GB"):
        raise ValueError(f"Unsupported boosting_backend: {backend}")
    if backend == "GB":
        if not PROTOCOL["fallback_reason"]:
            raise ValueError("Set fallback_reason to the observed XGBoost error before enabling GB.")
        for condition in items:
            if condition["model"] == "XGB":
                condition["model"] = "GB"
                condition["id"] = condition["id"].replace("XGB_", "GB_", 1)
    return items


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Per-row conversion. Shuffling a raw column before predict recomputes F1."""

    def __init__(self, features="F0"):
        self.features = features

    def fit(self, X, y=None):
        self._check_input(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def _check_input(self, X):
        if self.features not in ("F0", "F1"):
            raise ValueError("features must be F0 or F1")
        if not isinstance(X, pd.DataFrame) or set(X.columns) != set(RAW) or len(X.columns) != len(RAW):
            raise ValueError("Expected exactly 19 raw predictor columns, without customerID or Churn")

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")
        self._check_input(X)
        out = {}
        for col in NUMERIC:
            s = X[col]
            if not pd.api.types.is_numeric_dtype(s):
                s = s.astype("string").str.strip().replace("", pd.NA)
            out[col] = pd.to_numeric(s, errors="raise").astype(float)
        for col in CATEGORICAL:
            s = X[col].astype("string").str.strip()
            out[col] = s.astype(object).where(s.notna() & s.ne(""), np.nan)
        result = pd.DataFrame(out, index=X.index)
        if self.features == "F1":
            services = result.loc[:, list(SERVICES)]
            count = services.eq("Yes").sum(axis=1).astype(float)
            result["service_count"] = count.mask(services.isna().any(axis=1))
            months = result["tenure"]
            bins = pd.cut(months.where(months.ge(0) & months.mod(1).eq(0)),
                          [-np.inf, 6, 12, 24, np.inf], labels=["0–6", "7–12", "13–24", "25+"])
            result["tenure_group"] = bins.astype(object)
        return result


def build_pipeline(condition):
    """Return an unfitted raw-data pipeline; sklearn clones it for every fit."""
    code = condition["model"]
    feature_set = condition["features"]
    weight = condition["weight"]
    seed = PROTOCOL["seed"]
    params = PROTOCOL["baseline"][code].copy()
    if weight not in ("W0", "W1") or (weight == "W1" and code not in ("LR", "RF")):
        raise ValueError(f"Invalid model/weight pair: {code}/{weight}")
    if code in ("LR", "RF"):
        params["class_weight"] = "balanced" if weight == "W1" else None
    if code in ("CART", "RF", "XGB", "GB", "LR", "Dummy"):
        params["random_state"] = seed
    if code in ("KNN", "RF", "XGB"):
        params["n_jobs"] = 1
    factories = {"Dummy": DummyClassifier, "LR": LogisticRegression,
                 "RF": RandomForestClassifier, "KNN": KNeighborsClassifier,
                 "CART": DecisionTreeClassifier, "GB": GradientBoostingClassifier}
    if code == "XGB":
        from xgboost import XGBClassifier
        factories["XGB"] = XGBClassifier
    model = factories[code](**params)
    numeric = list(NUMERIC) + (["service_count"] if feature_set == "F1" else [])
    categorical = list(CATEGORICAL) + (["tenure_group"] if feature_set == "F1" else [])
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if code in ("LR", "KNN"):
        numeric_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         categorical),
    ], remainder="drop")
    return Pipeline([("features", FeatureBuilder(feature_set)), ("preprocess", pre), ("model", model)])


def grid(condition):
    if condition["tuning"] == "T0":
        return {}
    if condition["tuning"] != "T1":
        raise ValueError("tuning must be T0 or T1")
    return {"model__" + key: list(values)
            for key, values in PROTOCOL["grids"][condition["model"]].items()}
