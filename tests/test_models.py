"""Synthetic-only unit tests for the pipeline, grid contract, and metrics."""
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_validate

from src.metrics import positive_probability, scores
from src.models import CATEGORICAL, NUMERIC, SERVICES, FeatureBuilder, build_pipeline, conditions, grid


def raw(months):
    X = pd.DataFrame({c: ["No"] * len(months) for c in CATEGORICAL})
    X["SeniorCitizen"] = 0
    X["tenure"] = months
    X["MonthlyCharges"] = 50.0
    X["TotalCharges"] = "  "
    return X


class PipelineTests(unittest.TestCase):
    def test_protocol_matrix_and_grids(self):
        matrix = conditions()
        self.assertEqual(len(matrix), 19)
        self.assertEqual(len({c["id"] for c in matrix}), 19)
        self.assertEqual(len({tuple(c[k] for k in ("model", "features", "weight", "tuning"))
                              for c in matrix}), 19)
        for c in matrix:
            pipe = build_pipeline(c)
            params = grid(c)
            self.assertTrue(set(params) <= set(pipe.get_params()))
            if c["tuning"] == "T1":
                self.assertEqual(len(ParameterGrid(params)),
                                 {"LR": 4, "RF": 12, "KNN": 8, "CART": 8, "XGB": 8, "GB": 8}[c["model"]])
            else:
                self.assertEqual(params, {})
            if c["model"] in ("LR", "RF"):
                self.assertEqual(pipe[-1].class_weight, "balanced" if c["weight"] == "W1" else None)

    def test_feature_count_boundaries_and_recalculation(self):
        X = raw([0, 6, 7, 12, 13, 24, 25, 80, np.nan, -1])
        X.loc[0, list(SERVICES)] = "Yes"
        X.loc[1, SERVICES[0]] = " Yes "
        X.loc[2, SERVICES[0]] = np.nan
        X.loc[3, SERVICES[0]] = "No internet service"
        f = FeatureBuilder("F1").fit(X)
        z = f.transform(X)
        self.assertEqual(list(z.tenure_group[:8]), ["0–6","0–6","7–12","7–12","13–24","13–24","25+","25+"])
        self.assertTrue(z.tenure_group[8:].isna().all())
        self.assertEqual(z.shape[1], 21)
        self.assertTrue(z.TotalCharges.isna().all())
        self.assertTrue(pd.isna(z.service_count[2]))
        self.assertEqual(list(z.service_count[[0,1,3]]), [6,1,0])
        self.assertEqual(z.loc[3, SERVICES[0]], "No internet service")
        self.assertEqual(z.loc[0, "SeniorCitizen"], "0")
        changed = X.copy()
        changed.loc[[0, 3], SERVICES[0]] = X.loc[[3, 0], SERVICES[0]].values
        changed.loc[[0, 7], "tenure"] = X.loc[[7, 0], "tenure"].values
        after = f.transform(changed)
        self.assertEqual(list(after.service_count[[0,3]]), [5,1])
        self.assertEqual(list(after.tenure_group[[0,7]]), ["25+", "0–6"])
        with self.assertRaises(ValueError):
            FeatureBuilder().fit(X.assign(Churn="Yes"))
        self.assertEqual(FeatureBuilder("F0").fit_transform(X).shape[1], 19)

    def test_fold_only_fit_and_unknown_validation_category(self):
        X = raw([0,1,2,3,30,31,32,33,60,61,62,63])
        X["TotalCharges"] = ["", 20, 90, 90] * 3
        X["Contract"] = ["A"] * 5 + ["B"] * 4 + [""] * 3
        X["PaymentMethod"] = ["unique-" + str(i) for i in range(len(X))]
        y = np.tile([0, 1], 6)
        cond = next(c for c in conditions() if c["id"] == "LR_F1_W0_T0")
        cv = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))
        fitted = cross_validate(build_pipeline(cond), X, y, cv=cv, return_estimator=True, error_score="raise")
        for (train, val), pipe in zip(cv, fitted["estimator"]):
            outer_train = X.iloc[train]
            pre = pipe.named_steps["preprocess"]
            num = pre.named_transformers_["num"]
            cat = pre.named_transformers_["cat"]
            self.assertEqual(num["impute"].statistics_[2],
                             pd.to_numeric(outer_train.TotalCharges.replace("", np.nan)).median())
            self.assertAlmostEqual(num["scale"].mean_[0], outer_train.tenure.mean())
            self.assertEqual(cat["impute"].statistics_[CATEGORICAL.index("Contract")],
                             outer_train.Contract.replace("", np.nan).mode().iloc[0])
            payment_categories = cat["encode"].categories_[CATEGORICAL.index("PaymentMethod")]
            self.assertEqual(set(outer_train.PaymentMethod), set(payment_categories))
            self.assertFalse(set(X.iloc[val].PaymentMethod) & set(payment_categories))
            obs = positive_probability(pipe, X.iloc[val])
            self.assertTrue(np.isfinite(obs).all())

    def test_scaling_only_selected_models(self):
        for cond in conditions():
            pre = build_pipeline(cond).named_steps["preprocess"]
            tr = dict((name, pipe) for name, pipe, _ in pre.transformers)
            self.assertEqual("scale" in tr["num"].named_steps, cond["model"] in {"KNN", "LR"})


class MetricTests(unittest.TestCase):
    def test_probability_positive_class_may_be_first(self):
        class Reversed:
            classes_ = np.array([1, 0])
            def predict_proba(self, X):
                return np.array([[0.1, 0.9], [0.8, 0.2]])
        np.testing.assert_allclose(positive_probability(Reversed(), None), [0.1, 0.8])

    def test_scores_and_inclusive_threshold(self):
        observed = scores([0,1,1,0], [0.2,0.5,0.4,0.8])
        for metric in ("fp","tn","fn","tp"):
            self.assertEqual(observed[metric], 1)
        for metric in ("accuracy","precision","recall","f1","roc_auc"):
            self.assertEqual(observed[metric], 0.5)
        self.assertAlmostEqual(observed["ap"], (1/2 + 2/3)/2)
        self.assertEqual(scores([0,0,1,0], [0.2]*4)["ap"], 0.25)
        self.assertEqual(scores([0,0,1,0], [0.2]*4)["precision"], 0.0)


if __name__ == "__main__":
    unittest.main()
