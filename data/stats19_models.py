# Helper classes for the STATS19 FYP. Keep this file in the same folder as app.py and the saved .joblib model.
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

class XGBSeverity(ClassifierMixin, BaseEstimator):
    # XGBoost for Severity 1/2/3. XGBoost needs labels 0/1/2, so they are shifted inside.
    # class_weight='balanced' gives every class the same total weight (no records are added or removed).
    def __init__(self, n_estimators=400, max_depth=4, learning_rate=0.03, min_child_weight=5, subsample=0.85,
                 colsample_bytree=0.6, reg_lambda=5.0, class_weight=None, random_state=42, n_jobs=-1, device=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.device = device      # None = CPU; 'cuda' = GPU (needs xgboost >= 2.0 and an NVIDIA GPU)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        y0 = np.searchsorted(self.classes_, y)
        sw = compute_sample_weight('balanced', y0) if self.class_weight == 'balanced' else None
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight, subsample=self.subsample, colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda, objective='multi:softprob', tree_method='hist', eval_metric='mlogloss',
            random_state=self.random_state, n_jobs=self.n_jobs, verbosity=0,
            **({'device': self.device} if self.device else {}))
        self.model_.fit(X, y0, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


class WeightedRule(ClassifierMixin, BaseEstimator):
    # Wraps a FITTED pipeline and applies the decision-rule weights (Fatal, Serious, Slight) to its probabilities.
    # predict_proba is unchanged; predict uses the weights. app.py can keep calling predict / predict_proba.
    def __init__(self, pipeline=None, weights=(1.0, 1.0, 1.0)):
        self.pipeline = pipeline
        self.weights = weights

    @property
    def classes_(self):
        return self.pipeline.classes_

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict(self, X):
        p = self.pipeline.predict_proba(X) * np.asarray(self.weights, dtype=float)
        return self.classes_[np.argmax(p, axis=1)]
