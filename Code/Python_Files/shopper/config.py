"""Central configuration: paths, random seed, column groups and dataset metadata.

Every other module imports from here so that a single change (for example the
random seed or the test-set size) propagates through the whole project.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (resolved relative to this file, so the code works from any folder)
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent            # .../Code/Python_Files/shopper
PROJECT_ROOT = PACKAGE_DIR.parents[2]                     # project root folder
DATASET_DIR = PROJECT_ROOT / "Dataset"
DATA_PATH = DATASET_DIR / "online_shoppers_intention.csv"
RESULTS_DIR = PROJECT_ROOT / "Results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"

# ---------------------------------------------------------------------------
# Experimental protocol
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # fixed seed -> fully reproducible results
TEST_SIZE = 0.30           # 70 % training / 30 % testing (course requirement)
CV_FOLDS = 5               # stratified k-fold used for tuning and model selection
N_SEARCH_ITER = 40         # RandomizedSearchCV candidates per model
PRIMARY_METRIC = "average_precision"   # PR-AUC: threshold-free, robust to imbalance
N_BOOTSTRAP = 1000         # bootstrap resamples for test-set confidence intervals

# ---------------------------------------------------------------------------
# Dataset metadata (UCI Machine Learning Repository, dataset id 468)
# ---------------------------------------------------------------------------
TARGET = "Revenue"
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"
UCI_ZIP_URL = ("https://archive.ics.uci.edu/static/public/468/"
               "online+shoppers+purchasing+intention+dataset.zip")
DATASET_DOI = "https://doi.org/10.24432/C5F88Q"

# Raw input columns grouped by their statistical type.
# Page-count and duration features (Google Analytics session aggregates)
COUNT_DURATION_FEATURES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
]
# Google Analytics page metrics (rates are bounded in [0, 0.2])
GA_METRIC_FEATURES = ["BounceRates", "ExitRates", "PageValues"]
# Closeness of the visit date to a special day (0 .. 1)
CONTEXT_NUMERIC_FEATURES = ["SpecialDay"]

NUMERIC_FEATURES = COUNT_DURATION_FEATURES + GA_METRIC_FEATURES + CONTEXT_NUMERIC_FEATURES

# Integer-coded IDs are *nominal* (Browser 2 is not "more" than Browser 1),
# so they are one-hot encoded instead of being treated as numbers.
CATEGORICAL_FEATURES = ["Month", "OperatingSystems", "Browser", "Region",
                        "TrafficType", "VisitorType"]
BINARY_FEATURES = ["Weekend"]

RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

MONTH_ORDER = ["Feb", "Mar", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Display names / colours used consistently across every figure
MODEL_ORDER = ["Dummy (Baseline)", "Logistic Regression", "Decision Tree",
               "Random Forest", "K-Nearest Neighbors", "Gradient Boosting", "XGBoost"]
MODEL_COLORS = {
    "Dummy (Baseline)": "#9e9e9e",
    "Logistic Regression": "#1f77b4",
    "Decision Tree": "#ff7f0e",
    "Random Forest": "#2ca02c",
    "K-Nearest Neighbors": "#9467bd",
    "Gradient Boosting": "#d62728",
    "XGBoost": "#8c564b",
}


def ensure_dirs() -> None:
    """Create every output folder used by the project (idempotent)."""
    for folder in (DATASET_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
        folder.mkdir(parents=True, exist_ok=True)
