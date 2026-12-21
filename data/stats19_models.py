# Helper classes for the STATS19 FYP. Keep this file in the same folder as app.py and the saved .joblib model.
import numpy as np
import pandas as pd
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


class LGBMSeverity(ClassifierMixin, BaseEstimator):
    # LightGBM for Severity 1/2/3 with optional NATIVE categorical handling.
    # cat_idx = positions of the columns that hold integer category codes (ordinal encoded); None = every column is numeric.
    # class_weight='balanced' gives every class the same total weight (no records are added or removed).
    def __init__(self, n_estimators=500, num_leaves=31, max_depth=-1, learning_rate=0.05, min_child_samples=50,
                 colsample_bytree=0.8, reg_lambda=0.0, cat_smooth=10.0, class_weight=None, cat_idx=None,
                 random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.cat_smooth = cat_smooth
        self.class_weight = class_weight
        self.cat_idx = cat_idx
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        from lightgbm import LGBMClassifier
        self.classes_ = np.unique(y)
        self.model_ = LGBMClassifier(
            n_estimators=self.n_estimators, num_leaves=self.num_leaves, max_depth=self.max_depth,
            learning_rate=self.learning_rate, min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda, cat_smooth=self.cat_smooth,
            class_weight=self.class_weight, importance_type='gain', random_state=self.random_state,
            n_jobs=self.n_jobs, verbosity=-1)
        cat = [int(i) for i in self.cat_idx] if self.cat_idx else 'auto'
        self.model_.fit(np.asarray(X), y, categorical_feature=cat)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


class CatBoostSeverity(ClassifierMixin, BaseEstimator):
    # CatBoost for Severity 1/2/3 (ordered boosting, native categorical features).
    # cat_idx = positions of the columns that hold integer category codes; None = every column is numeric.
    # CatBoost needs integer category columns, so they are converted here (the codes come from the ordinal encoder).
    def __init__(self, iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=3.0, class_weight=None, cat_idx=None,
                 random_state=42, n_jobs=-1):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.class_weight = class_weight
        self.cat_idx = cat_idx
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _frame(self, X):
        df = pd.DataFrame(np.asarray(X))
        for j in (self.cat_idx or []):
            df[int(j)] = np.rint(df[int(j)].to_numpy()).astype(np.int64)
        return df

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.classes_ = np.unique(y)
        y0 = np.searchsorted(self.classes_, y)
        extra = {'auto_class_weights': 'Balanced'} if self.class_weight == 'balanced' else {}
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg, loss_function='MultiClass', random_seed=self.random_state,
            thread_count=self.n_jobs, verbose=0, allow_writing_files=False,
            cat_features=[int(i) for i in self.cat_idx] if self.cat_idx else None, **extra)
        self.model_.fit(self._frame(X), y0)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(self._frame(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def feature_importances_(self):
        return np.asarray(self.model_.get_feature_importance(), dtype=float)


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
