"""Feature engineering implemented as a scikit-learn transformer.

All engineered features are *row-wise* and *stateless*: each one is computed
from a single session's own values, and nothing is learned from other rows.
Because the transformer sits inside the model pipeline it is applied
identically to training folds, validation folds, the test set and any new
session at prediction time, so it cannot leak information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES = [
    "TotalPages",              # total pages viewed in the session
    "TotalDuration",           # total seconds spent on all page types
    "ProductDurationPerPage",  # average seconds per product page (engagement depth)
    "ProductPageShare",        # share of visited pages that are product pages
    "HasPageValue",            # 1 if the visitor reached any page with a page value
]


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise ratio that returns 0 instead of NaN/inf when denominator is 0."""
    ratio = numerator / denominator.replace(0, np.nan)
    return ratio.fillna(0.0)


class SessionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add behavioural summary features to the raw session table."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["TotalPages"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
        X["TotalDuration"] = (X["Administrative_Duration"] + X["Informational_Duration"]
                              + X["ProductRelated_Duration"])
        X["ProductDurationPerPage"] = _safe_ratio(X["ProductRelated_Duration"], X["ProductRelated"])
        X["ProductPageShare"] = _safe_ratio(X["ProductRelated"], X["TotalPages"])
        X["HasPageValue"] = (X["PageValues"] > 0).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(self.feature_names_in_ if input_features is None else input_features)
        return np.asarray(base + ENGINEERED_FEATURES, dtype=object)
