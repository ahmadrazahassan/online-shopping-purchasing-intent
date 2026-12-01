"""Preprocessing pipeline, model definitions and hyper-parameter search spaces.

Every model is wrapped in the same leakage-safe pipeline:

    raw session -> SessionFeatureEngineer -> ColumnTransformer -> classifier

Because the scaler, the one-hot encoder and the classifier are fitted *inside*
the pipeline, cross-validation re-fits them on each training fold only, and the
held-out test set never influences any learned parameter.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config
from .features import SessionFeatureEngineer

# Heavy right-skewed, non-negative features -> log1p then standardise
SKEWED_FEATURES = config.COUNT_DURATION_FEATURES + [
    "PageValues", "TotalPages", "TotalDuration", "ProductDurationPerPage"]
# Bounded proportions -> standardise only
BOUNDED_FEATURES = ["BounceRates", "ExitRates", "SpecialDay", "ProductPageShare"]
# Already 0/1 -> pass through unchanged
BINARY_MODEL_FEATURES = ["Weekend", "HasPageValue"]


def build_preprocessor(drop_features: tuple[str, ...] = ()) -> ColumnTransformer:
    """Column-wise preprocessing. `drop_features` supports ablation studies."""
    def keep(columns):
        return [c for c in columns if c not in drop_features]

    skewed_pipe = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = OneHotEncoder(
        handle_unknown="infrequent_if_exist",  # unseen category at test time -> 'infrequent'
        min_frequency=0.01,                     # categories < 1 % of training rows are grouped
        sparse_output=False,
    )
    return ColumnTransformer(
        transformers=[
            ("skewed", skewed_pipe, keep(SKEWED_FEATURES)),
            ("bounded", StandardScaler(), keep(BOUNDED_FEATURES)),
            ("binary", "passthrough", keep(BINARY_MODEL_FEATURES)),
            ("categorical", categorical_pipe, keep(config.CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator, drop_features: tuple[str, ...] = ()) -> Pipeline:
    """Full leakage-safe pipeline: feature engineering -> preprocessing -> model."""
    return Pipeline([
        ("features", SessionFeatureEngineer()),
        ("preprocess", build_preprocessor(drop_features)),
        ("model", estimator),
    ])


def get_model_zoo(imbalance_ratio: float, random_state: int = config.RANDOM_STATE) -> dict:
    """Return {name: (default_estimator, search_space)}.

    `imbalance_ratio` = negatives / positives in the *training* set; it is used
    as a candidate value for XGBoost's `scale_pos_weight`.
    The default estimator uses library defaults (plus a fixed seed) and is the
    'before tuning' reference. Search spaces are sampled by RandomizedSearchCV.
    `None` means the model is not tuned (baseline).
    """
    return {
        "Dummy (Baseline)": (
            DummyClassifier(strategy="prior"),
            None,
        ),
        "Logistic Regression": (
            LogisticRegression(solver="saga", max_iter=5000, random_state=random_state),
            {
                "model__C": loguniform(1e-3, 1e2),                # inverse regularisation strength
                "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],   # L2 ... elastic-net ... L1
                "model__class_weight": [None, "balanced"],        # cost-sensitive learning
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "model__max_depth": [3, 4, 5, 6, 8, 10, 12, 15, None],
                "model__min_samples_leaf": [1, 5, 10, 20, 50, 100],
                "model__min_samples_split": [2, 10, 20, 50],
                "model__criterion": ["gini", "entropy", "log_loss"],
                "model__class_weight": [None, "balanced"],
                "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3, 5e-3],  # cost-complexity pruning
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state),
            {
                "model__n_estimators": [200, 300, 500],
                "model__max_depth": [None, 8, 12, 16, 24],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.3, 0.5],
                "model__class_weight": [None, "balanced", "balanced_subsample"],
            },
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": list(range(5, 102, 2)),     # odd k avoids ties
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],                               # Manhattan vs Euclidean
            },
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "model__n_estimators": randint(100, 601),
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_depth": [2, 3, 4, 5],
                "model__subsample": [0.6, 0.7, 0.8, 0.9, 1.0],    # stochastic boosting
                "model__min_samples_leaf": [1, 5, 10, 20, 40],
                "model__max_features": [None, "sqrt", 0.5],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=random_state, n_jobs=1, tree_method="hist",
                          eval_metric="logloss"),
            {
                "model__n_estimators": randint(100, 701),
                "model__learning_rate": loguniform(0.01, 0.3),
                "model__max_depth": randint(2, 8),
                "model__min_child_weight": [1, 3, 5, 10],
                "model__subsample": uniform(0.6, 0.4),            # 0.6 .. 1.0
                "model__colsample_bytree": uniform(0.5, 0.5),     # 0.5 .. 1.0
                "model__gamma": [0.0, 0.5, 1.0, 2.0],
                "model__reg_lambda": loguniform(0.1, 10),
                "model__scale_pos_weight": [1.0, 2.0, 3.0, round(imbalance_ratio, 2)],
            },
        ),
    }


# Short, viva-friendly justification for each model (reused in notebook & report)
MODEL_RATIONALE = {
    "Dummy (Baseline)": "Always outputs the training class prior (predicts 'no purchase'). "
                        "Any useful model must beat it.",
    "Logistic Regression": "Linear, probabilistic and interpretable (coefficients = log-odds). "
                           "Strong reference for tabular data.",
    "Decision Tree": "Non-linear, rule-based and fully transparent; captures thresholds such as "
                     "'PageValues > 0' but prone to over-fitting without pruning.",
    "Random Forest": "Bagged ensemble of de-correlated trees; reduces the variance of a single tree "
                     "and handles mixed feature types well.",
    "K-Nearest Neighbors": "Instance-based, non-parametric; tests whether similar browsing sessions "
                           "share the same outcome. Sensitive to scaling and dimensionality.",
    "Gradient Boosting": "Sequential ensemble of shallow trees that corrects previous errors; "
                         "usually state of the art on tabular data.",
    "XGBoost": "Regularised, optimised gradient boosting (L2 penalty, shrinkage, column subsampling) "
               "with built-in class re-weighting (scale_pos_weight).",
}
