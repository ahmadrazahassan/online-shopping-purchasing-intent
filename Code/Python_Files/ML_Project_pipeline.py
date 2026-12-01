#!/usr/bin/env python
# coding: utf-8

# # Comparative Analysis of Machine Learning Models for Predicting Online Shopping Purchase Intention
# 
# **Course:** Introduction to Machine Learning &nbsp;|&nbsp; **Project type:** Supervised binary classification<br>
# **Group members:** Ahmad Raza Hassan (SAP ID 70148590) and Abdul Rehman Ch (SAP ID 70149114) &nbsp;|&nbsp; **University:** The University of Lahore, Lahore, Pakistan
# 
# ---
# 
# ### Problem statement
# Fewer than one in six visits to an online store ends in a purchase. If a retailer can tell, from how a visitor browses, whether the session is likely to end in a purchase, it can target the undecided visitors (discounts, chat support, reminders) and avoid spending marketing budget on visitors who would have bought anyway or will never buy.
# **This project predicts whether an online shopping session will end in a purchase (`Revenue = 1`) from the visitor's browsing behaviour and session context.**
# 
# ### Objectives
# 1. Build a leakage-free, reproducible ML pipeline (EDA, preprocessing, tuning, evaluation) on a real e-commerce dataset.
# 2. Compare a majority-class baseline with **six** classifiers (Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbours, Gradient Boosting, XGBoost) using imbalance-aware metrics.
# 3. Identify which behavioural features drive purchase predictions, and test whether the best model still works when the most dominant feature (`PageValues`) is unavailable.
# 
# ### Machine-learning formulation
# | Item | Description |
# |---|---|
# | Target variable | `Revenue` (1 = session ended with a purchase, 0 = no purchase) |
# | Input features | 17 session attributes: 10 numeric (page counts, durations, Google Analytics metrics) and 7 categorical (month, OS, browser, region, traffic type, visitor type, weekend) |
# | Problem type | Supervised **binary classification** on **imbalanced** data (about 15.6 % positives) |
# | Primary metric | **PR-AUC** (average precision) for model selection, plus F1, recall, precision, specificity, ROC-AUC, MCC |
# 
# ### Project questions
# - **Q1.** Can session-level browsing behaviour predict whether a visitor will make a purchase, clearly better than a naive baseline?
# - **Q2.** Which machine learning model gives the best overall performance when judged with several imbalance-aware metrics?
# - **Q3.** Which features are most important for predicting a purchase, and how much does the model depend on `PageValues`?

# ### Dataset and what this project adds
# **Online Shoppers Purchasing Intention Dataset**, UCI Machine Learning Repository, id 468 (Sakar & Kastro, 2018), DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q), licence CC BY 4.0.
# 12,330 sessions from one year of an online retailer's Google Analytics logs; each session belongs to a different user. Requirements check: **12,330 rows ≥ 10,000** and **17 independent features ≥ 10** (the target is not counted).
# 
# The dataset is a well-known benchmark: Sakar et al. (2019) introduced it with MLP/LSTM models, and many later studies compare classifiers on it. Many of those studies apply oversampling *before* splitting, report accuracy only, or tune on the test set. This project contributes:
# - a **strictly leakage-safe protocol**: duplicates removed before splitting, every preprocessing step fitted inside cross-validation folds, the decision threshold chosen on training data only, and the test set used exactly once;
# - **imbalance-aware evaluation** (PR-AUC, F1, MCC, specificity) with **bootstrap confidence intervals** and **McNemar significance tests**, instead of accuracy alone;
# - a **deployment-realism analysis**: how performance changes when the dominant but possibly unavailable feature `PageValues` is removed.

# ## 1. Setup and reproducibility

# In[1]:


# Standard library
import sys, json, platform, time, os
from pathlib import Path

# Scientific stack
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn, xgboost, shap, scipy
from scipy.stats import mannwhitneyu, chi2_contingency
from IPython.display import display

# scikit-learn utilities
from sklearn.base import clone
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     RandomizedSearchCV, cross_validate, cross_val_predict,
                                     cross_val_score, learning_curve)
from sklearn.inspection import permutation_importance


def find_code_dir() -> Path:
    """Locate the Code/ folder whether the notebook runs from Code/ or the project root."""
    for base in [Path.cwd(), *Path.cwd().parents]:
        for candidate in (base, base / "Code"):
            if (candidate / "Python_Files" / "shopper").exists():
                return candidate
    raise FileNotFoundError("Could not find Code/Python_Files/shopper")


CODE_DIR = find_code_dir()
sys.path.insert(0, str(CODE_DIR / "Python_Files"))

# Project package (Code/Python_Files/shopper): config, data, feature engineering, models, plots
from shopper import config, data, evaluation, plots
from shopper.features import ENGINEERED_FEATURES
from shopper.models import MODEL_RATIONALE, build_pipeline, get_model_zoo

config.ensure_dirs()
np.random.seed(config.RANDOM_STATE)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

# Set to False to skip the ~5-minute hyper-parameter search and reload the saved best parameters
RUN_SEARCH = True

print(f"Project root : {config.PROJECT_ROOT}")
print(f"Random seed  : {config.RANDOM_STATE} | test size: {config.TEST_SIZE:.0%} | CV folds: {config.CV_FOLDS}")


# In[2]:


# Record the experimental environment (reported in the Methodology section)
environment = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "processor": platform.processor(),
    "logical_cpus": os.cpu_count(),
    "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__,
    "matplotlib": plt.matplotlib.__version__,
}
(config.TABLE_DIR / "environment.json").write_text(json.dumps(environment, indent=2))
pd.Series(environment, name="value").to_frame()


# ### Workflow overview
# The diagram summarises the experimental protocol followed in this notebook. The test set is separated in step 4 and is not used again until step 8.

# In[3]:


plots.workflow_diagram(); plt.show()


# ## 2. Data loading and understanding
# The CSV is read from `Dataset/`. If it is missing, `data.load_raw_dataset()` downloads the official archive from the UCI repository.

# In[4]:


raw_df = data.load_raw_dataset()
print(f"Rows (sessions): {raw_df.shape[0]:,}")
print(f"Columns        : {raw_df.shape[1]}  ->  {raw_df.shape[1] - 1} input features + 1 target ('{config.TARGET}')")
display(raw_df.head())


# In[5]:


# Data types and a data dictionary explaining every variable
descriptions = {
    "Administrative": "Number of administrative pages visited (account, login, settings)",
    "Administrative_Duration": "Total seconds spent on administrative pages",
    "Informational": "Number of informational pages visited (about, contact, shipping info)",
    "Informational_Duration": "Total seconds spent on informational pages",
    "ProductRelated": "Number of product-related pages visited",
    "ProductRelated_Duration": "Total seconds spent on product-related pages",
    "BounceRates": "Average bounce rate of visited pages (share of visits that leave after that single page)",
    "ExitRates": "Average exit rate of visited pages (share of page views that were the last in a session)",
    "PageValues": "Average Google Analytics 'page value' of visited pages (value of pages seen before a transaction)",
    "SpecialDay": "Closeness of the visit date to a special day such as Valentine's Day (0-1)",
    "Month": "Month of the visit (Jan and Apr are absent from the data)",
    "OperatingSystems": "Operating system of the visitor (integer-coded category)",
    "Browser": "Browser of the visitor (integer-coded category)",
    "Region": "Geographic region of the visitor (integer-coded category)",
    "TrafficType": "Traffic source, e.g. direct, banner, SMS (integer-coded category)",
    "VisitorType": "Returning_Visitor, New_Visitor or Other",
    "Weekend": "Whether the session took place on a weekend",
    "Revenue": "TARGET - whether the session ended with a purchase",
}
data_dictionary = pd.DataFrame({
    "dtype": raw_df.dtypes.astype(str),
    "role": ["target" if c == config.TARGET else
             ("numeric" if c in config.NUMERIC_FEATURES else "categorical")
             for c in raw_df.columns],
    "unique values": raw_df.nunique(),
    "description": pd.Series(descriptions),
})
data_dictionary.to_csv(config.TABLE_DIR / "data_dictionary.csv")
data_dictionary


# In[6]:


# Missing values and duplicate records
quality = pd.DataFrame({"missing values": raw_df.isna().sum(),
                        "missing %": raw_df.isna().mean() * 100})
print(f"Total missing values : {int(raw_df.isna().sum().sum())}")
print(f"Exact duplicate rows : {int(raw_df.duplicated().sum())}")
duplicates = raw_df[raw_df.duplicated(keep=False)]
print("\nProfile of duplicated rows (all copies):")
display(duplicates[["ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
                    "PageValues", "Revenue"]].describe().loc[["count", "mean", "min", "max"]])


# In[7]:


# Basic descriptive statistics of the numeric features
desc = raw_df[config.NUMERIC_FEATURES].describe().T
desc["skewness"] = raw_df[config.NUMERIC_FEATURES].skew()
desc["% zeros"] = (raw_df[config.NUMERIC_FEATURES] == 0).mean() * 100
desc.to_csv(config.TABLE_DIR / "descriptive_statistics.csv")
desc


# **Interpretation - data understanding.**
# - The raw file has **12,330 sessions and 18 columns**: 10 numeric inputs, 7 categorical/binary inputs and the binary target `Revenue`. Both requirements are met (≥ 10,000 rows, ≥ 10 features).
# - There are **no missing values**, so no imputation is needed.
# - There are **125 exact duplicate rows**. All of them are single-page bounce sessions (one product page, zero duration, bounce and exit rate 0.2, no purchase).
# - Every numeric feature is **right-skewed** (skewness 1.96-7.58) and many are **zero-inflated**: 78 % of sessions have `PageValues = 0`, 79 % never open an informational page, and 90 % are not near a special day.
# - A few extreme sessions stretch the scale. The longest product-browsing session lasts 17.8 hours, while the median lasts 599 s.
# 
# Consequences: means are poor summaries here, so medians and non-parametric tests are used below, and scale-sensitive models will need a log-type transformation.

# **Data provenance.** Copies of this dataset are also published on Kaggle and OpenML. Before modelling, every copy found in the project folder was compared with the official UCI file (SHA-256 hashes and a row-by-row comparison; see `Dataset/Data_Provenance_Check.txt`). All of them contain exactly the same 12,330 sessions, so they are mirrors, not extra data. Merging them would duplicate every session and leak test rows into training, so only the official UCI file is used.

# ### 2.1 Data cleaning (before splitting)
# Only two operations are done before the train/test split, and neither learns anything from the data, so they cannot leak test information:
# 1. **Type harmonisation**: `Weekend` and `Revenue` become 0/1 integers, and the label `June` becomes `Jun` to match the other month abbreviations.
# 2. **Exact duplicate removal**: the 125 extra copies are all one-page, zero-duration bounce sessions with no purchase. If kept, identical rows could fall into both the training and the test set, so the model would be tested on rows it had already memorised and the test scores would be too optimistic.

# In[8]:


df, cleaning_report = data.clean_dataset(raw_df)
(config.TABLE_DIR / "cleaning_report.json").write_text(json.dumps(cleaning_report, indent=2))
pd.Series(cleaning_report, name="value").to_frame()


# ## 3. Exploratory Data Analysis (EDA)
# All EDA below uses the cleaned dataset (12,205 sessions). Every graph is followed by its interpretation.
# ### 3.1 Target distribution and class imbalance

# In[9]:


plots.target_distribution(df); plt.show()
counts = df[config.TARGET].value_counts()
print(f"No purchase: {counts[0]:,} | Purchase: {counts[1]:,} | imbalance ratio = {counts[0] / counts[1]:.2f} : 1")
print(f"Accuracy of always predicting 'no purchase' = {counts[0] / counts.sum():.3f}")


# **Interpretation - class imbalance.** The classes are clearly imbalanced: **10,297 sessions (84.4 %) end without a purchase and only 1,908 (15.6 %) end with one**, a ratio of about 5.4 : 1. A model that always answers "no purchase" is already 84.4 % accurate, yet it would never find a single buyer. Accuracy is therefore **not** used to select models.
# 
# The imbalance shapes the rest of the design:
# 1. a **stratified** train/test split;
# 2. **class weighting and decision-threshold tuning**;
# 3. **PR-AUC, F1, recall and MCC** as the main evaluation metrics.

# ### 3.2 Distributions of numeric features (histograms)

# In[10]:


plots.numeric_histograms(df); plt.show()


# **Interpretation - histograms.** Every numeric feature has a long right tail and a large spike at zero; the log-scaled y-axis is what makes the rare large values visible at all. Most visitors open a few pages for a few minutes, while a small minority browse for hours. `BounceRates` and `ExitRates` are capped at 0.2 and show a second peak exactly at 0.2, produced by one-page sessions. Distributions like these distort Euclidean distances (KNN) and linear decision boundaries (Logistic Regression), so a **`log1p` transform followed by standardisation** is applied inside the model pipeline.

# In[11]:


plots.log_density_by_class(df); plt.show()


# **Interpretation - distributions by outcome.** After the log transform, buyers (orange) are shifted to the **right** on `ProductRelated`, `ProductRelated_Duration` and `Administrative` (more pages, more time), and to the **left** on `ExitRates` and `BounceRates` (they rarely leave straight away). The `PageValues` panel stands out: almost all non-buyers sit at zero, while buyers form a separate group at positive values. Engagement depth is informative, but `PageValues` is clearly the strongest single signal.

# ### 3.3 Box plots: numeric features vs. outcome

# In[12]:


plots.boxplots_by_target(df); plt.show()
group_medians = df.groupby(config.TARGET)[config.NUMERIC_FEATURES].median().T
group_medians.columns = ["median (no purchase)", "median (purchase)"]
group_medians


# **Interpretation - box plots.** The medians confirm the density plots:
# - buyers view a median of **29 product pages for about 1,110 s (≈ 18.5 min)**, against 16 pages and 526 s for non-buyers;
# - buyers' median `ExitRates` is lower (0.016 vs 0.028), and their median `BounceRates` is 0;
# - buyers' median `PageValues` is 16.8, while non-buyers' is 0.
# 
# Apart from `PageValues`, the boxes of the two groups overlap heavily, so no single engagement feature separates buyers from non-buyers. A good model has to **combine several weak engagement signals** with the strong `PageValues` signal, which is the setting where tree ensembles usually excel.

# ### 3.4 Outlier detection (1.5 × IQR rule)
# A value is flagged when it lies outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR]. The question is whether the outliers are **errors** (to be removed) or **genuine heavy-tailed behaviour** (to be kept and transformed).

# In[13]:


def iqr_outlier_table(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    rows = []
    for col in columns:
        q1, q3 = frame[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged = (frame[col] < q1 - 1.5 * iqr) | (frame[col] > q3 + 1.5 * iqr)
        rows.append({
            "Feature": col,
            "Upper fence": q3 + 1.5 * iqr,
            "Outliers (n)": int(flagged.sum()),
            "Outlier %": 100 * flagged.mean(),
            "Outlier % (no purchase)": 100 * flagged[frame[config.TARGET] == 0].mean(),
            "Outlier % (purchase)": 100 * flagged[frame[config.TARGET] == 1].mean(),
            "Purchase rate among outliers %": 100 * frame.loc[flagged, config.TARGET].mean() if flagged.any() else np.nan,
        })
    return pd.DataFrame(rows).set_index("Feature")

outliers = iqr_outlier_table(df, config.NUMERIC_FEATURES)
outliers.to_csv(config.TABLE_DIR / "outlier_summary.csv")
plots.outlier_summary_plot(outliers); plt.show()
outliers


# **Interpretation - outliers.** The 1.5×IQR rule flags between 3 % and 22 % of sessions per feature. These values are **not errors**: every value is plausible (for example, a long browsing session).
# 
# Buyers are over-represented among the outliers of the engagement features:
# - 15 % of buyers are outliers on `ProductRelated`, against 7 % of non-buyers;
# - the purchase rate among `ProductRelated_Duration` outliers is 30 %, about twice the overall rate.
# 
# For `PageValues` the IQR is zero (Q1 = Q3 = 0), so **every** positive value is flagged, and removing those outliers would delete 81 % of all buyers. Removing outliers would therefore throw away exactly the sessions the model must recognise.
# 
# **Decision:** keep all values, and reduce their leverage with `log1p` scaling. Tree-based models are largely unaffected by extreme values anyway.

# ### 3.5 Correlation analysis

# In[14]:


plots.correlation_heatmap(df); plt.show()
corr = df[config.NUMERIC_FEATURES + ["Weekend", config.TARGET]].corr(method="spearman")
print("Spearman correlation of each feature with Revenue:")
display(corr[config.TARGET].drop(config.TARGET).sort_values(ascending=False).to_frame("rho with Revenue"))
pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
         .rename("rho").reset_index().query("abs(rho) >= 0.7").sort_values("rho", ascending=False))
print("Highly correlated feature pairs (|rho| >= 0.7):")
pairs


# **Interpretation - correlation.**
# - `PageValues` has by far the strongest monotonic association with purchase (**ρ = 0.63**). It is followed by `ProductRelated_Duration` (0.21) and `ProductRelated` (0.19). `ExitRates` (−0.25) and `BounceRates` (−0.14) are negatively associated.
# - Each page count is strongly correlated with its own duration (ρ = 0.88-0.95). `BounceRates` and `ExitRates` are also linked (Spearman 0.59, Pearson 0.90).
# - This multicollinearity does not hurt tree ensembles, but it makes linear coefficients unstable. That is why Logistic Regression is **regularised** (L1/L2 mix tuned) and why the final interpretation relies on **permutation importance** rather than raw coefficients.

# In[15]:


plots.bounce_exit_scatter(df); plt.show()


# **Interpretation - BounceRates vs ExitRates.** The two rates rise together, and there is a dense cluster at (0.2, 0.2) made of one-page sessions that almost never convert. Purchases (orange) are concentrated in the low-rate corner: sessions in which visitors keep navigating are the ones that end in a purchase. Both features are kept because, at low bounce rates, `ExitRates` still varies and still carries information.

# ### 3.6 Categorical and contextual features vs. purchase

# In[16]:


plots.categorical_purchase_rates(df); plt.show()
visitor = df.groupby("VisitorType")[config.TARGET].agg(sessions="size", purchase_rate="mean")
month = df.groupby("Month")[config.TARGET].agg(sessions="size", purchase_rate="mean").reindex(config.MONTH_ORDER)
display(visitor)
month.T


# **Interpretation - categorical features.**
# - **Month:** the purchase rate rises from **1.7 % in February to 25.5 % in November**, the pre-holiday / Black-Friday period, which also has the second-highest traffic. May has the most sessions but only 11 % conversion.
# - **VisitorType:** new visitors convert more often (**24.9 %**) than returning visitors (**14.1 %**). Many returning sessions seem to be comparison or browsing visits.
# - **Weekend:** weekend sessions convert slightly more often (17.5 % vs 15.1 %).
# - **SpecialDay:** the purchase rate is *lower* close to a special day (3-8 %) than on ordinary days (16.7 %), so visits just before a holiday are often exploratory.
# - **TrafficType** varies strongly (≈ 5-28 %), while **Region** varies little (13-17 %).
# 
# These category-specific effects justify **one-hot encoding**. Treating the integer codes as numbers would wrongly impose an order (Browser 2 > Browser 1).

# ### 3.7 The most informative feature: `PageValues`

# In[17]:


plots.pagevalues_relationship(df); plt.show()
has_value = df["PageValues"] > 0
print(f"Sessions with PageValues > 0 : {has_value.mean():.1%}")
print(f"Purchase rate if PageValues > 0 : {df.loc[has_value, config.TARGET].mean():.1%}")
print(f"Purchase rate if PageValues = 0 : {df.loc[~has_value, config.TARGET].mean():.1%}")
print(f"Share of all purchases that have PageValues > 0 : {has_value[df[config.TARGET] == 1].mean():.1%}")


# **Interpretation - PageValues.** The purchase rate rises steadily with `PageValues`, from **3.9 %** when the value is zero to **81 %** when it is above 50. Only 22 % of sessions have a positive page value, yet they contain **80.6 % of all purchases**.
# 
# Caution: Google Analytics computes this metric from the value of pages that preceded *earlier* transactions on the site. It therefore partly encodes past purchase outcomes, and its value at an early point of a live session may be incomplete. Section 11 measures how much the models depend on it.

# ### 3.8 Statistical tests of feature-target relationships
# - **Numeric features:** Mann-Whitney U test (non-parametric, because the features are strongly skewed). The effect size is the rank-biserial correlation *r* = 2U/(n₁n₂) − 1, where a positive *r* means buyers tend to have **higher** values.
# - **Categorical features:** Chi-square test of independence, with Cramér's V as the effect size.

# In[18]:


buyers, others = df[df[config.TARGET] == 1], df[df[config.TARGET] == 0]
numeric_tests = []
for col in config.NUMERIC_FEATURES:
    u, p = mannwhitneyu(buyers[col], others[col], alternative="two-sided")
    numeric_tests.append({"Feature": col, "U statistic": u, "p-value": p,
                          "rank-biserial r": 2 * u / (len(buyers) * len(others)) - 1})
numeric_tests = pd.DataFrame(numeric_tests).set_index("Feature").sort_values("rank-biserial r", key=abs, ascending=False)

categorical_tests = []
for col in config.CATEGORICAL_FEATURES + config.BINARY_FEATURES:
    table = pd.crosstab(df[col], df[config.TARGET])
    chi2, p, dof, _ = chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    categorical_tests.append({"Feature": col, "chi2": chi2, "dof": dof, "p-value": p, "Cramer's V": cramers_v})
categorical_tests = pd.DataFrame(categorical_tests).set_index("Feature").sort_values("Cramer's V", ascending=False)

numeric_tests.to_csv(config.TABLE_DIR / "eda_numeric_tests.csv")
categorical_tests.to_csv(config.TABLE_DIR / "eda_categorical_tests.csv")
display(numeric_tests.style.format({"U statistic": "{:,.0f}", "p-value": "{:.2e}", "rank-biserial r": "{:.3f}"}))
categorical_tests.style.format({"chi2": "{:,.1f}", "p-value": "{:.2e}", "Cramer's V": "{:.3f}"})


# **Interpretation - statistical tests.**
# - **Numeric features:** all ten differ significantly between buyers and non-buyers (Mann-Whitney, every p < 10⁻²¹). Ranked by effect size:
#   - large: `PageValues` (**r = +0.73**);
#   - moderate: `ExitRates` (-0.40), `ProductRelated_Duration` (+0.34) and `ProductRelated` (+0.31);
#   - small: the informational features (≈ +0.12) and `SpecialDay` (-0.07).
# - **Categorical features:** `Month` (Cramér's V = 0.18), `TrafficType` (0.17) and `VisitorType` (0.10) are most associated with purchase. `Region` is **not** significant (p = 0.29).
# 
# With more than 12,000 samples even tiny differences become "significant", so the **effect sizes**, not the p-values, are what tell us which features matter.

# ### EDA summary - what we learned and how it shapes the modelling
# | Finding | Consequence for the pipeline |
# |---|---|
# | Imbalance of about 5.4 : 1 | Stratified split, class weights, threshold tuning, PR-AUC/F1/MCC instead of accuracy |
# | Heavy skew and zero-inflation | `log1p` and standardisation inside the pipeline; outliers kept because they are informative |
# | `PageValues` dominates (ρ = 0.63, r = 0.73) | Expect it to be the top feature; run an ablation study without it |
# | Engagement depth and exit behaviour matter | Engineered features: `TotalDuration`, `ProductDurationPerPage`, `ProductPageShare`, ... |
# | Strong seasonality and visitor-type effects | One-hot encode `Month`, `VisitorType`, `TrafficType` |
# | Collinear count/duration pairs | Regularised Logistic Regression; permutation importance for interpretation |

# ## 4. Data preprocessing
# | Step | Technique | Why |
# |---|---|---|
# | Missing values | None needed (0 missing). The pipeline still uses `handle_unknown` for unseen categories. | Verified in Section 2. |
# | Duplicates | 125 exact duplicates removed **before** splitting | Stops identical rows from appearing in both train and test. |
# | Outliers | **Kept**, then reduced with a `log1p` transform | They are genuine long or valuable sessions, and buyers are over-represented among them (Section 3.4). Removing them would delete signal. |
# | Feature engineering | `TotalPages`, `TotalDuration`, `ProductDurationPerPage`, `ProductPageShare`, `HasPageValue` | Summarise engagement depth and intent. All are computed per row with no fitted statistics. |
# | Skewed numeric | `log1p` then `StandardScaler` | Compresses heavy tails (skew up to 7.6). Needed by the distance-based (KNN) and linear (LR) models. |
# | Bounded rates | `StandardScaler` | Puts rates on the same scale as the other features. |
# | Categorical IDs | `OneHotEncoder(min_frequency=1 %)` | `Browser=2` is a label, not a quantity. Categories with fewer than 1 % of training rows are grouped into "infrequent" to avoid sparse, noisy columns. |
# | Class imbalance | Stratified split, cost-sensitive learning (`class_weight`, `scale_pos_weight`) **tuned as a hyper-parameter**, and a **decision threshold chosen on training data** | Avoids creating synthetic sessions (SMOTE). The threshold directly controls the precision/recall trade-off. |
# | Feature selection | Embedded: L1/elastic-net in LR, tree-based splitting, `max_features`, plus a `PageValues` ablation study | Keeps the full feature set for a fair comparison while still assessing redundancy (e.g. ExitRates vs. BounceRates). |
# 
# **Data leakage prevention.** Every learned transformation (scaler means and standard deviations, one-hot categories) sits inside a scikit-learn `Pipeline`. During cross-validation these are re-fitted on the training folds only; the 30 % test set is never seen until the final evaluation.

# ## 5. Train-test split (70 % / 30 %, stratified)
# A **stratified** 70/30 split is used because the classes are imbalanced: stratification keeps the purchase rate (about 15.6 %) identical in both partitions, so the test estimate is not distorted by a lucky or unlucky share of buyers.

# In[19]:


X, y = data.split_features_target(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)

split_summary = pd.DataFrame({
    "sessions": [len(X_train), len(X_test)],
    "share": [len(X_train) / len(X), len(X_test) / len(X)],
    "purchases": [int(y_train.sum()), int(y_test.sum())],
    "purchase rate": [y_train.mean(), y_test.mean()],
}, index=["train", "test"])
split_summary.to_csv(config.TABLE_DIR / "split_summary.csv")
split_summary


# In[20]:


# Inspect the preprocessing output (fitted on the TRAINING set only)
demo_pipe = build_pipeline(estimator="passthrough")
X_train_transformed = demo_pipe.fit_transform(X_train)
feature_names = demo_pipe[:-1].get_feature_names_out()
print(f"Raw input features      : {X_train.shape[1]}")
print(f"Engineered features     : {len(ENGINEERED_FEATURES)} -> {ENGINEERED_FEATURES}")
print(f"Model-ready features    : {X_train_transformed.shape[1]} (after log/scale/one-hot)")
print("Scaled numeric features now have mean ~0 and std ~1 on the training set:")
pd.DataFrame(X_train_transformed, columns=feature_names)[["PageValues", "ProductRelated_Duration", "ExitRates"]].describe().loc[["mean", "std"]]


# ## 6. Machine-learning models
# A **Dummy (majority-class) baseline** plus **six** classifiers from four model families (linear, single tree, bagging/boosting ensembles, instance-based):

# In[21]:


imbalance_ratio = float((y_train == 0).sum() / (y_train == 1).sum())
model_zoo = get_model_zoo(imbalance_ratio=imbalance_ratio)
pd.DataFrame({
    "family": ["Baseline", "Linear", "Tree", "Bagging ensemble", "Instance-based",
               "Boosting ensemble", "Boosting ensemble"],
    "why selected": [MODEL_RATIONALE[m] for m in model_zoo],
    "tuned hyper-parameters": [", ".join(k.replace("model__", "") for k in space) if space else "-"
                               for _, space in model_zoo.values()],
}, index=list(model_zoo))


# ## 7. Training, hyper-parameter tuning and cross-validation
# **Protocol (training set only):**
# 1. **Before tuning**: 5-fold stratified CV of each model with library-default hyper-parameters.
# 2. **Tuning**: `RandomizedSearchCV` with 40 sampled configurations × 5 stratified folds. It optimises **PR-AUC** (average precision), which ignores the decision threshold and focuses on the minority (purchase) class. Random search is used instead of grid search because it explores large, mixed continuous/discrete spaces more efficiently for the same budget (Bergstra & Bengio, 2012).
# 3. **After tuning**: CV of the best configuration on the *same folds*, so the before/after comparison is paired. Then a refit on the full training set.
# 
# Why these hyper-parameters: **regularisation** (`C`, `l1_ratio`, `ccp_alpha`, `min_samples_leaf`, `gamma`, `reg_lambda`) controls over-fitting; **capacity** (`max_depth`, `n_estimators`, `n_neighbors`) controls model complexity; **class weighting** (`class_weight`, `scale_pos_weight`) handles the imbalance; **stochasticity** (`subsample`, `max_features`, `colsample_bytree`) de-correlates ensemble members.

# In[22]:


cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
params_path = config.TABLE_DIR / "best_params.json"
saved_params = json.loads(params_path.read_text()) if params_path.exists() else {}


def to_builtin(value):
    """Convert numpy scalars to plain Python so parameters can be stored as JSON."""
    return value.item() if hasattr(value, "item") else value


default_models, tuned_models, best_params, cv_rows = {}, {}, {}, []
for name, (estimator, space) in model_zoo.items():
    start = time.perf_counter()
    # (1) Default hyper-parameters
    default_pipe = build_pipeline(clone(estimator))
    default_cv = cross_validate(default_pipe, X_train, y_train, cv=cv,
                                scoring=evaluation.CV_SCORING, n_jobs=-1)
    default_models[name] = default_pipe.fit(X_train, y_train)

    # (2) Hyper-parameter search (baseline has nothing to tune)
    if space is None:
        params, tuned_cv = {}, default_cv
    else:
        if RUN_SEARCH or name not in saved_params:
            search = RandomizedSearchCV(build_pipeline(clone(estimator)), space,
                                        n_iter=config.N_SEARCH_ITER, scoring=config.PRIMARY_METRIC,
                                        cv=cv, n_jobs=-1, random_state=config.RANDOM_STATE)
            search.fit(X_train, y_train)
            params = {k: to_builtin(v) for k, v in search.best_params_.items()}
        else:
            params = saved_params[name]
        # (3) Paired CV of the tuned configuration on the same folds
        tuned_cv = cross_validate(build_pipeline(clone(estimator)).set_params(**params),
                                  X_train, y_train, cv=cv, scoring=evaluation.CV_SCORING, n_jobs=-1)

    tuned_models[name] = build_pipeline(clone(estimator)).set_params(**params).fit(X_train, y_train)
    best_params[name] = params
    cv_rows.append({
        "Model": name,
        "Default CV PR-AUC": default_cv["test_pr_auc"].mean(), "Default CV PR-AUC std": default_cv["test_pr_auc"].std(),
        "Tuned CV PR-AUC": tuned_cv["test_pr_auc"].mean(), "Tuned CV PR-AUC std": tuned_cv["test_pr_auc"].std(),
        "Default CV F1": default_cv["test_f1"].mean(), "Tuned CV F1": tuned_cv["test_f1"].mean(),
        "Default CV ROC-AUC": default_cv["test_roc_auc"].mean(), "Tuned CV ROC-AUC": tuned_cv["test_roc_auc"].mean(),
        "Tuned CV Recall": tuned_cv["test_recall"].mean(), "Tuned CV Precision": tuned_cv["test_precision"].mean(),
        "Seconds": time.perf_counter() - start,
    })
    print(f"{name:<22} default PR-AUC={default_cv['test_pr_auc'].mean():.4f} -> "
          f"tuned {tuned_cv['test_pr_auc'].mean():.4f}   ({time.perf_counter() - start:5.1f}s)")

params_path.write_text(json.dumps(best_params, indent=2))
cv_table = pd.DataFrame(cv_rows).set_index("Model")
cv_table["PR-AUC gain"] = cv_table["Tuned CV PR-AUC"] - cv_table["Default CV PR-AUC"]
cv_table.to_csv(config.TABLE_DIR / "cv_default_vs_tuned.csv")
cv_table.drop(columns=["Seconds"])


# In[23]:


plots.tuning_effect(cv_table); plt.show()
best_params_table = pd.DataFrame(
    [{"Model": m, "Best hyper-parameters": ", ".join(f"{k.replace('model__', '')}={v:.4g}" if isinstance(v, float)
                                                     else f"{k.replace('model__', '')}={v}" for k, v in p.items()) or "-"}
     for m, p in best_params.items()]).set_index("Model")
best_params_table.to_csv(config.TABLE_DIR / "best_params_table.csv")
best_params_table


# **Interpretation - effect of tuning.** Tuning improved every model, but by very different amounts (5-fold CV PR-AUC on the training set):
# - **Decision Tree:** the largest gain, 0.369 → 0.702. The default tree grows until its leaves are pure and memorises the training data. The search chose `min_samples_leaf = 100` with balanced class weights, which is strong regularisation and gives smoother probability estimates.
# - **KNN:** 0.608 → 0.722, by moving from k = 5 to **k = 41** distance-weighted neighbours. Averaging over more neighbours reduces variance in the noisy, high-dimensional one-hot space.
# - **XGBoost:** +0.029, from a slow learning rate (0.014) with 474 shallow trees (depth 4), `gamma = 2.0` and column subsampling. These are all regularisation choices.
# - **Random Forest, Gradient Boosting and Logistic Regression:** already close to their best with default settings (+0.005 to +0.014). Ensembles and regularised linear models are known to be robust to their defaults.
# 
# The search kept `class_weight = None` for Logistic Regression and Random Forest, and chose only a moderate `scale_pos_weight = 2` for XGBoost. When the decision threshold is tuned separately, re-weighting the classes adds little to the *ranking* quality that PR-AUC measures. The fold-to-fold standard deviations are small (≤ 0.016), so the gains are stable rather than fold-specific.

# ### 7.1 Model selection and decision threshold (training data only)
# - **Model selection:** the final model is the one with the highest **mean tuned CV PR-AUC on the training set**. The test set plays no part in choosing it.
# - **Threshold:** a probability threshold of 0.5 is rarely optimal on imbalanced data. For each model, 5-fold **out-of-fold** probabilities on the training set are used to find the threshold that maximises F1, and that threshold is then frozen. The Dummy baseline keeps 0.5 (= majority-class prediction).

# In[24]:


oof_proba, thresholds = {}, {}
for name, pipe in tuned_models.items():
    oof_proba[name] = cross_val_predict(clone(pipe), X_train, y_train, cv=cv,
                                        method="predict_proba", n_jobs=-1)[:, 1]
    thresholds[name] = 0.5 if name == "Dummy (Baseline)" else evaluation.best_f1_threshold(y_train, oof_proba[name])

ml_models = [m for m in tuned_models if m != "Dummy (Baseline)"]
best_name = cv_table.loc[ml_models, "Tuned CV PR-AUC"].idxmax()
print(f"Selected model (highest training CV PR-AUC): {best_name}")
plots.threshold_curve(y_train, oof_proba[best_name], thresholds[best_name], best_name); plt.show()
pd.Series(thresholds, name="F1-optimal threshold (training OOF)").to_frame()


# **Interpretation - decision thresholds.**
# - For most models the F1-optimal threshold is well **below 0.5** (0.29-0.35). Unweighted models are cautious about the rare class, so lowering the threshold trades a little precision for a large gain in recall.
# - The Decision Tree's threshold is **above** 0.5 (0.73), because balanced class weights already push its purchase probabilities up.
# - XGBoost's threshold is close to 0.5 (0.52), because `scale_pos_weight = 2` partly re-balances it.
# - For the selected model (Random Forest), the training F1 curve is **flat between about 0.30 and 0.45**, so the exact choice of 0.351 is not fragile.
# 
# These thresholds use only out-of-fold predictions on the training set, so they add no test-set leakage.

# ## 8. Final evaluation on the held-out test set
# The test set (3,662 sessions, never used before this point) is now scored **once** for every model.
# 
# **Metrics and why they fit this problem**
# - **PR-AUC**: the primary metric. It summarises precision across all recall levels and is sensitive to minority-class performance; a random model scores about 0.156 (the prevalence).
# - **ROC-AUC**: ranking quality across thresholds. It can look optimistic under imbalance, so it is reported but not used for selection.
# - **Recall (sensitivity)**: share of real buyers the model finds, i.e. missed sales opportunities.
# - **Precision**: share of predicted buyers who really buy, i.e. wasted marketing actions.
# - **Specificity**: share of non-buyers correctly left alone.
# - **F1 and MCC**: single-number summaries of the confusion matrix that remain informative under imbalance.
# - **Accuracy**: reported for completeness only, because always predicting "no purchase" already reaches about 84 %.

# In[25]:


test_proba = {name: pipe.predict_proba(X_test)[:, 1] for name, pipe in tuned_models.items()}
test_pred = {name: (test_proba[name] >= thresholds[name]).astype(int) for name in tuned_models}

results_tuned = evaluation.metrics_table(
    {n: evaluation.compute_metrics(y_test, test_proba[n], thresholds[n]) for n in tuned_models}, config.MODEL_ORDER)
results_tuned_050 = evaluation.metrics_table(
    {n: evaluation.compute_metrics(y_test, test_proba[n], 0.5) for n in tuned_models}, config.MODEL_ORDER)
results_default = evaluation.metrics_table(
    {n: evaluation.compute_metrics(y_test, m.predict_proba(X_test)[:, 1], 0.5) for n, m in default_models.items()},
    config.MODEL_ORDER)

results_tuned.to_csv(config.TABLE_DIR / "test_results_tuned_threshold.csv")
results_tuned_050.to_csv(config.TABLE_DIR / "test_results_tuned_threshold_050.csv")
results_default.to_csv(config.TABLE_DIR / "test_results_default_models.csv")

main_cols = ["Threshold", "Accuracy", "Precision", "Recall", "Specificity", "F1", "MCC", "ROC-AUC", "PR-AUC"]
print("Table A - Tuned models, F1-optimal threshold chosen on training data (MAIN RESULT)")
display(results_tuned[main_cols].style.format("{:.3f}").highlight_max(axis=0, subset=main_cols[1:], color="#c7e9c0"))


# In[26]:


print("Table B - Tuned models at the default 0.5 threshold")
display(results_tuned_050[main_cols].style.format("{:.3f}"))
print("Table C - Default (untuned) models at 0.5 threshold")
results_default[main_cols].style.format("{:.3f}")


# **Interpretation - test-set comparison.**
# 
# **Q1. Is ML better than the baseline?** Yes, by a wide margin. The Dummy model reaches 84.4 % accuracy but finds **zero buyers** (recall 0, F1 0, MCC 0). Every learned model:
# - raises PR-AUC from 0.156 to **0.685-0.750**, about 4.8× the baseline;
# - raises MCC from 0 to 0.60-0.63.
# 
# **Ranking (Table A).**
# - The three tree ensembles lead on the threshold-free metrics (ROC-AUC 0.928-0.934, PR-AUC 0.740-0.750).
# - Among the learned models, **XGBoost** has the best test F1 (0.690), precision (0.661), specificity (0.932) and MCC (0.630).
# - **Gradient Boosting** is next (F1 0.680), then **Random Forest**, the model selected on training CV (F1 0.677).
# - **Logistic Regression** is surprisingly competitive (F1 0.669), which shows that much of the signal is close to monotonic.
# - **KNN** and the **single Decision Tree** reach the highest recall (0.755 and 0.750) but with lower precision, i.e. more false alarms.
# 
# **Effect of the threshold (Table A vs B).** At the default threshold of 0.5, Random Forest finds only 58.0 % of buyers (F1 0.655). With the training-chosen threshold of 0.35 it finds **72.6 %** (F1 0.677): about 83 more real buyers in the test set, at the cost of 130 more false alarms. Threshold moving is a cheap and effective answer to class imbalance.
# 
# **Effect of tuning (Table C vs A).** Tuning mainly rescued the weak defaults. Test PR-AUC rose from 0.401 to 0.685 for the Decision Tree and from 0.586 to 0.699 for KNN. Gains for the ensembles were small, consistent with the CV results.
# 
# **Comparison with published work.** Our XGBoost (F1 0.690, ROC-AUC 0.934, PR-AUC 0.750, MCC 0.630) closely matches Ding (2026) on the same dataset (F1 0.679, ROC-AUC 0.933, PR-AUC 0.745, MCC 0.618). It is slightly above Ajibade et al. (2026), who report F1 0.66 and AUPR 0.70-0.71. This agreement suggests the protocol is sound and the scores are not inflated by leakage.

# In[27]:


plots.metric_comparison(results_tuned); plt.show()


# ### 8.1 ROC and Precision-Recall curves

# In[28]:


plots.roc_curves(y_test, test_proba); plt.show()
plots.pr_curves(y_test, test_proba); plt.show()


# **Interpretation - ROC and PR curves.**
# - **ROC curves:** every learned model sits far above the diagonal. The ensembles reach ROC-AUC ≈ 0.93, meaning that for a randomly chosen buyer/non-buyer pair the model ranks the buyer higher about 93 % of the time.
# - **Why the PR curves matter more:** ROC-AUC looks flattering under imbalance because the false-positive rate is divided by the large number of non-buyers. The **PR curves are the more honest view**. The baseline is a flat line at the purchase rate (0.156), and the best curves stay above 0.80 precision up to about 0.45 recall, then decline.
# - **The three ensembles** are almost indistinguishable over the whole curve.
# - **Logistic Regression** loses precision at very low recall, i.e. among its most confident predictions.
# - **KNN and the single tree** drop off earlier in the 0.4-0.7 recall range.

# ### 8.2 Confusion matrices

# In[29]:


plots.confusion_matrices(y_test, test_pred); plt.show()
results_tuned[["TP", "FP", "TN", "FN"]].astype(int)


# **Interpretation - confusion matrices (test set, 572 buyers, 3090 non-buyers).**
# - **Random Forest (selected):** correctly identifies **415 buyers (72.6 %)** and correctly leaves alone 2,851 non-buyers (92.3 %). It misses 157 buyers and raises 239 false alarms.
# - **Business meaning:** a missed buyer is a lost sale, while a false alarm only costs an unnecessary offer or pop-up. The F1-optimal threshold balances the two. A retailer that values sales more than offers would lower the threshold further to gain recall.
# - **XGBoost** produces the fewest false alarms (211).
# - **KNN** finds the most buyers (432), but at 303 false alarms.

# ### 8.3 Statistical reliability of the comparison
# - **Bootstrap 95 % confidence intervals** (1,000 resamples of the test set) show how much each score could vary on a different sample of sessions.
# - **McNemar's exact test** checks whether the best model's errors differ significantly from each other model's errors on the same test sessions.
# - **Repeated stratified CV** (5 folds × 3 repeats on the training set) shows the stability of each tuned model.

# In[30]:


ci_rows = {}
for name in tuned_models:
    ci = evaluation.bootstrap_ci(y_test, test_proba[name], thresholds[name],
                                 n_boot=config.N_BOOTSTRAP, random_state=config.RANDOM_STATE)
    ci_rows[name] = {k: f"[{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in ci.items()}
ci_table = pd.DataFrame(ci_rows).T.loc[config.MODEL_ORDER]
for metric in ["F1", "Recall", "Precision", "ROC-AUC", "PR-AUC"]:     # point estimate next to its CI
    ci_table.insert(ci_table.columns.get_loc(f"{metric} CI"), metric, results_tuned[metric].round(3))
ci_table.to_csv(config.TABLE_DIR / "bootstrap_ci.csv")
display(ci_table)

mcnemar_rows = {other: evaluation.mcnemar_test(y_test, test_pred[best_name], test_pred[other])
                for other in tuned_models if other != best_name}
mcnemar_table = pd.DataFrame(mcnemar_rows).T.rename(columns={
    "A correct / B wrong": f"{best_name} right, other wrong", "B correct / A wrong": f"other right, {best_name} wrong"})
mcnemar_table["significant (p<0.05)"] = mcnemar_table["p-value"] < 0.05
mcnemar_table.to_csv(config.TABLE_DIR / "mcnemar_vs_best.csv")
mcnemar_table


# In[31]:


repeated_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=config.RANDOM_STATE)
fold_scores = pd.DataFrame({
    name: cross_val_score(clone(pipe), X_train, y_train, cv=repeated_cv,
                          scoring=config.PRIMARY_METRIC, n_jobs=-1)
    for name, pipe in tuned_models.items()})
fold_scores.to_csv(config.TABLE_DIR / "repeated_cv_pr_auc.csv", index=False)
plots.cv_fold_boxplot(fold_scores); plt.show()
fold_scores.agg(["mean", "std", "min", "max"]).T.sort_values("mean", ascending=False)


# **Interpretation - statistical reliability.**
# - **Bootstrap intervals:** the 95 % intervals of the three ensembles overlap almost completely. For example, F1 is [0.647, 0.707] for Random Forest and [0.660, 0.719] for XGBoost, and PR-AUC is [0.703, 0.776] vs [0.715, 0.784]. Their test differences are therefore **within sampling noise**.
# - **McNemar test** (selected Random Forest vs each other model):
#   - Random Forest is significantly better than the baseline, the Decision Tree and KNN (p < 0.01);
#   - it is **not** significantly different from Logistic Regression (p = 0.33) or Gradient Boosting (p = 1.00);
#   - XGBoost makes significantly fewer errors (p = 0.004), mainly because its threshold produces fewer false positives (211 vs 239) at almost the same number of true positives.
# - **Repeated CV:** 15 folds on the training set give the same ranking: Random Forest 0.758 ≈ XGBoost 0.757 ≈ Gradient Boosting 0.757, with fold standard deviations of about 0.015.
# 
# **Conclusion:** the three tree ensembles are statistically tied on ranking quality. Random Forest was selected by a rule fixed *before* the test evaluation (highest training CV PR-AUC). Picking XGBoost after seeing its test score would be selection on the test set, i.e. a form of leakage. In deployment, XGBoost would be an equally valid choice.

# ### 8.4 Probability calibration

# In[32]:


plots.calibration_plot(y_test, {m: test_proba[m] for m in
                                ["Logistic Regression", "Random Forest", "Gradient Boosting", "XGBoost"]}); plt.show()
results_tuned[["Brier"]].T


# **Interpretation - calibration.** A calibrated model's "30 %" really means that about 30 % of such sessions buy, which matters when probabilities drive business rules such as budgets or offer levels.
# - Logistic Regression, Random Forest and Gradient Boosting lie close to the diagonal (Brier score ≈ 0.070-0.073).
# - **XGBoost over-estimates** purchase probability in the middle range, e.g. a predicted 0.58 corresponds to an observed rate of about 0.42. This is the expected side effect of `scale_pos_weight = 2`, and it explains why its best threshold is about 0.52 rather than about 0.35. If calibrated probabilities were required, Platt scaling or isotonic regression could correct it without changing its ranking.

# ## 9. Feature importance and interpretation
# Four complementary views:
# 1. **Permutation importance** of the selected model on the **test set**: how much PR-AUC drops when one raw feature is shuffled. It is model-agnostic and measured on unseen data.
# 2. **SHAP values** (TreeExplainer): each feature's contribution to each individual prediction, with direction.
# 3. **Logistic-regression coefficients**: direction and size of linear effects, as change in log-odds per standard deviation.
# 4. **Impurity-based importances** of the tree ensembles, as a cross-check.

# In[33]:


best_pipe = tuned_models[best_name]
perm = permutation_importance(best_pipe, X_test, y_test, scoring=config.PRIMARY_METRIC,
                              n_repeats=10, random_state=config.RANDOM_STATE, n_jobs=-1)
perm_table = (pd.DataFrame({"Importance": perm.importances_mean, "Std": perm.importances_std},
                           index=X_test.columns).sort_values("Importance", ascending=False))
perm_table.to_csv(config.TABLE_DIR / "permutation_importance_best.csv")
plots.importance_bar(perm_table, f"Permutation importance on the test set - {best_name}",
                     "res_09_permutation_importance"); plt.show()
perm_table.head(10)


# In[34]:


# SHAP explanation of the selected model (computed on a 1,000-session test sample for speed)
X_test_sample = X_test.sample(n=1000, random_state=config.RANDOM_STATE)
X_test_model_ready = pd.DataFrame(best_pipe[:-1].transform(X_test_sample),
                                  columns=best_pipe[:-1].get_feature_names_out(), index=X_test_sample.index)
explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
shap_values = explainer(X_test_model_ready)
if shap_values.values.ndim == 3:            # some tree models return one set per class
    shap_values = shap_values[:, :, 1]
plt.figure(figsize=(9, 7))                  # fresh figure so nothing else is drawn underneath
shap.plots.beeswarm(shap_values, max_display=15, show=False, plot_size=None)
plt.title(f"SHAP summary - {best_name} (test sample)", fontweight="bold")
plt.tight_layout(); plt.savefig(config.FIG_DIR / "res_11_shap_summary.png", dpi=200, bbox_inches="tight"); plt.show()
shap_importance = (pd.Series(np.abs(shap_values.values).mean(axis=0), index=X_test_model_ready.columns)
                   .sort_values(ascending=False).rename("mean |SHAP|"))
shap_importance.to_csv(config.TABLE_DIR / "shap_importance_best.csv")
shap_importance.head(10).to_frame()


# In[35]:


lr_pipe = tuned_models["Logistic Regression"]
lr_coefs = pd.Series(lr_pipe.named_steps["model"].coef_[0], index=lr_pipe[:-1].get_feature_names_out())
lr_coefs.sort_values().to_csv(config.TABLE_DIR / "lr_coefficients.csv")
plots.lr_coefficients(lr_coefs); plt.show()

tree_importance = pd.DataFrame({
    name: pd.Series(tuned_models[name].named_steps["model"].feature_importances_,
                    index=tuned_models[name][:-1].get_feature_names_out())
    for name in ["Random Forest", "Gradient Boosting", "XGBoost"]})
tree_importance = tree_importance.loc[tree_importance.mean(axis=1).sort_values(ascending=False).index]
tree_importance.to_csv(config.TABLE_DIR / "tree_impurity_importance.csv")
tree_importance.head(10)


# **Interpretation - feature importance (Q3).**
# - **All four views agree that `PageValues` dominates.** Shuffling it on the test set drops the selected model's PR-AUC by **0.531**, more than ten times any other feature. In SHAP, `PageValues` and its indicator `HasPageValue` are the two largest contributors, and high page values push predictions strongly towards "purchase".
# - **Second tier:**
#   - **`Month`** (permutation 0.032; SHAP shows November raises and May lowers the purchase probability) captures seasonality;
#   - **`ExitRates`** (0.023) and **`BounceRates`** (0.010): high values lower the probability, because a visitor who leaves pages quickly rarely buys;
#   - **`ProductRelated`** (0.024) and **`ProductRelated_Duration`** (0.018): deeper product browsing increases the probability;
#   - **`Administrative`** (0.019): account and login pages signal intent;
#   - **`VisitorType`** (0.010): new visitors are more likely to buy.
# - **Negligible:** `Region`, `Browser`, `OperatingSystems`, `SpecialDay` and the informational features (importance ≈ 0, some slightly negative, i.e. pure noise). This matches the EDA, where `Region` was not even statistically associated.
# - **Logistic Regression coefficients** tell the same story in log-odds: `HasPageValue` (+1.63), `PageValues` (+0.84) and `Month_Nov` (+0.81) are the largest positive effects; `ExitRates` (−0.52), `Month_May` (−0.41) and returning visitors (−0.35) are the largest negative ones.
# 
# **Business reading:** purchase is driven by *how far down the purchase funnel* the visitor got (`PageValues`), *how engaged* they are (product pages, time, low exit rate), *who* they are (new vs returning) and *when* they visit (November). The device and location they use hardly matter.

# ## 10. Error analysis

# In[36]:


best_test_pred = test_pred[best_name]
outcome = np.select(
    [(y_test == 1) & (best_test_pred == 1), (y_test == 0) & (best_test_pred == 1),
     (y_test == 1) & (best_test_pred == 0), (y_test == 0) & (best_test_pred == 0)],
    ["TP (buyer found)", "FP (false alarm)", "FN (missed buyer)", "TN (correct no)"], default="")
profile_cols = ["PageValues", "ProductRelated", "ProductRelated_Duration", "ExitRates", "BounceRates", "Administrative"]
error_profile = (X_test.assign(Outcome=outcome).groupby("Outcome")[profile_cols].median()
                 .assign(sessions=pd.Series(outcome).value_counts(),
                         **{"% with PageValues>0": X_test.assign(Outcome=outcome)
                            .groupby("Outcome")["PageValues"].apply(lambda s: 100 * (s > 0).mean())}))
error_profile.to_csv(config.TABLE_DIR / "error_profile_best.csv")
print("Median feature values per outcome group (selected model, test set):")
display(error_profile)

segment = X_test.assign(actual=y_test.values, predicted=best_test_pred)
segment_errors = pd.concat({
    "VisitorType": segment.groupby("VisitorType").apply(lambda g: pd.Series({
        "sessions": len(g), "recall": (g.predicted[g.actual == 1] == 1).mean(),
        "false-positive rate": (g.predicted[g.actual == 0] == 1).mean()}), include_groups=False),
    "Month": segment.groupby("Month").apply(lambda g: pd.Series({
        "sessions": len(g), "recall": (g.predicted[g.actual == 1] == 1).mean() if (g.actual == 1).any() else np.nan,
        "false-positive rate": (g.predicted[g.actual == 0] == 1).mean()}), include_groups=False).reindex(config.MONTH_ORDER),
})
segment_errors.to_csv(config.TABLE_DIR / "segment_errors_best.csv")
plots.probability_distribution(y_test, test_proba[best_name], thresholds[best_name], best_name); plt.show()
segment_errors


# **Interpretation - error analysis.** The table explains *where* the model fails:
# - **Missed buyers (FN, n = 157)** have a median `PageValues` of **0**; only 29 % have any page value. They are often highly engaged (median 33 product pages, 24 min), but without the page-value signal the model cannot tell them apart from long window-shopping sessions.
# - **False alarms (FP, n = 239)**: 99 % have a positive page value and low exit rates, i.e. they *look* like buyers. These visitors reached valuable pages but did not complete the purchase, much like abandoned baskets.
# - **Correct predictions:** true positives (median `PageValues` 26.7) and true negatives (median 0, only 4 % positive) differ mainly through that same feature.
# - **By segment:** recall is lower for returning visitors (0.72) than for new visitors (0.75). By month, recall is lowest in July (0.59) and November (0.65), and September and November have the highest false-positive rates (0.14 and 0.12): in those months many sessions show strong purchase intent without completing a purchase.
# 
# The model's errors are therefore mostly a direct consequence of its reliance on `PageValues`. This motivates the ablation study below and suggests that sequence-level signals (cart events, time since last action) would be the most valuable additional data.

# ## 11. Sensitivity analysis: what if `PageValues` is not available?
# `PageValues` is computed by Google Analytics from the value of pages that previously **led to transactions**. In a real-time system it may not be available early in a session, and on a new website it does not exist at all. Each tuned model is therefore re-trained **with the same hyper-parameters** but without `PageValues` and the derived `HasPageValue`. This is a post-hoc robustness check, not used for model selection.

# In[37]:


drop = ("PageValues", "HasPageValue")
ablation_rows = {}
for name, (estimator, _) in model_zoo.items():
    if name == "Dummy (Baseline)":
        continue
    pipe = build_pipeline(clone(estimator), drop_features=drop).set_params(**best_params[name])
    oof = cross_val_predict(clone(pipe), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    thr = evaluation.best_f1_threshold(y_train, oof)
    proba = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    m = evaluation.compute_metrics(y_test, proba, thr)
    ablation_rows[name] = {"PR-AUC (all features)": results_tuned.loc[name, "PR-AUC"],
                           "PR-AUC (no PageValues)": m["PR-AUC"],
                           "ROC-AUC (all features)": results_tuned.loc[name, "ROC-AUC"],
                           "ROC-AUC (no PageValues)": m["ROC-AUC"],
                           "F1 (all features)": results_tuned.loc[name, "F1"],
                           "F1 (no PageValues)": m["F1"],
                           "Recall (no PageValues)": m["Recall"]}
ablation = pd.DataFrame(ablation_rows).T
ablation["PR-AUC drop"] = ablation["PR-AUC (all features)"] - ablation["PR-AUC (no PageValues)"]
ablation.to_csv(config.TABLE_DIR / "pagevalues_ablation.csv")
plots.ablation_plot(ablation); plt.show()
ablation.style.format("{:.3f}")


# **Interpretation - PageValues ablation.** Removing `PageValues` (and the derived `HasPageValue`) roughly **halves the PR-AUC of every model**:
# - XGBoost: 0.750 → 0.384;
# - Random Forest: 0.740 → 0.374;
# - ROC-AUC falls from about 0.93 to about 0.76;
# - F1 falls from about 0.68 to 0.39-0.43.
# 
# The drop is very similar across models (−0.345 to −0.380), so the dependence is a property of the **data**, not of one algorithm. Ding (2026) found the same on this dataset (PR-AUC 0.745 → 0.370).
# 
# Two conclusions follow:
# 1. Behavioural features alone still carry real signal: PR-AUC ≈ 0.35 on average, about 2.3× the 0.156 baseline, with the tree ensembles still on top.
# 2. Most of the headline performance comes from a feature that summarises past conversions. A real-time system that cannot compute `PageValues` early in a session should expect performance much closer to the ablated numbers. This is the most important practical caveat of this dataset.

# ### 11.1 Learning curve of the selected model

# In[38]:


sizes, train_scores, val_scores = learning_curve(
    clone(best_pipe), X_train, y_train, cv=cv, scoring=config.PRIMARY_METRIC,
    train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1, shuffle=True, random_state=config.RANDOM_STATE)
plots.learning_curve_plot(sizes, train_scores, val_scores, best_name); plt.show()
learning_table = pd.DataFrame({"training sessions": sizes, "train PR-AUC": train_scores.mean(axis=1),
                               "CV PR-AUC": val_scores.mean(axis=1), "CV PR-AUC std": val_scores.std(axis=1)})
learning_table.to_csv(config.TABLE_DIR / "learning_curve.csv", index=False)
learning_table.set_index("training sessions").T


# **Interpretation - learning curve.** The cross-validated PR-AUC rises from 0.708 with 683 training sessions to 0.759 with 6,834, and is still rising slowly at the end. The training score falls from 0.992 to 0.948. The remaining gap between training and CV shows some variance (the forest fits the training data closely), but the gap narrows as data grows. **More sessions would still help**, although with diminishing returns: the first 2,400 sessions deliver most of the performance.

# ## 12. Save the final model and experiment metadata

# In[39]:


final_metadata = {
    "selected_model": best_name,
    "selection_rule": "highest mean 5-fold CV PR-AUC on the training set",
    "decision_threshold": thresholds[best_name],
    "hyper_parameters": best_params[best_name],
    "test_metrics": {k: float(v) for k, v in results_tuned.loc[best_name].items()},
    "input_features": config.RAW_FEATURES,
    "dataset": {"source": config.UCI_PAGE_URL, "doi": config.DATASET_DOI, **cleaning_report},
    "split": {"test_size": config.TEST_SIZE, "stratified": True, "random_state": config.RANDOM_STATE},
    "environment": environment,
}
joblib.dump({"pipeline": best_pipe, "threshold": thresholds[best_name], "metadata": final_metadata},
            config.MODEL_DIR / "final_model.joblib")
(config.MODEL_DIR / "final_model_metadata.json").write_text(json.dumps(final_metadata, indent=2, default=str))

# Example: score four real held-out sessions (two buyers, two non-buyers) with the saved model.
# joblib.load unpickles the file, so only load model files you created yourself (as here).
bundle = joblib.load(config.MODEL_DIR / "final_model.joblib")
example_idx = list(y_test[y_test == 1].index[:2]) + list(y_test[y_test == 0].index[:2])
examples = X_test.loc[example_idx].copy()
examples["P(purchase)"] = bundle["pipeline"].predict_proba(examples)[:, 1].round(3)
examples["predicted"] = (examples["P(purchase)"] >= bundle["threshold"]).astype(int)
examples["actual"] = y_test.loc[example_idx].values
examples[["ProductRelated", "ProductRelated_Duration", "PageValues", "ExitRates", "VisitorType",
          "P(purchase)", "predicted", "actual"]]


# ## 13. Answers to the project questions
# 
# **Q1. Can session-level browsing behaviour predict whether a visitor will purchase, clearly better than a naive baseline?**
# **Yes.** On 3,662 unseen test sessions the selected Random Forest reaches:
# - PR-AUC **0.740** vs **0.156** for the baseline (≈ 4.7×);
# - ROC-AUC **0.928**, F1 **0.677** and MCC **0.614**;
# - recall **72.6 %** of buyers, while still correctly ignoring 92.3 % of non-buyers.
# 
# The baseline finds no buyer at all, and McNemar's test confirms the difference (p < 10⁻¹¹). Even without `PageValues` the models remain about 2.3× better than the baseline on PR-AUC.
# 
# **Q2. Which model performs best overall?**
# The **tree ensembles: Random Forest, Gradient Boosting and XGBoost**. They lead on ROC-AUC (0.93), PR-AUC (0.74-0.75), F1 (0.68-0.69) and MCC (0.61-0.63), and their differences lie within bootstrap confidence intervals.
# - **Random Forest** was selected by the pre-defined rule (best training CV PR-AUC, confirmed by repeated CV).
# - **XGBoost** achieved the best single test scores (F1 0.690, MCC 0.630) and the fewest false alarms.
# - **Logistic Regression** is a strong, interpretable runner-up (F1 0.669).
# - **KNN and the single Decision Tree** trade precision for recall.
# 
# **Q3. Which features are most important, and how much does the model depend on `PageValues`?**
# - `PageValues` dominates every importance method (permutation, SHAP, coefficients, impurity).
# - It is followed by `Month` (November seasonality), `ExitRates`/`BounceRates`, product-page engagement (`ProductRelated`, `ProductRelated_Duration`), `Administrative` pages and `VisitorType`.
# - Technical and location attributes (`Browser`, `OperatingSystems`, `Region`) are negligible.
# - Removing `PageValues` halves PR-AUC (≈ 0.74 → 0.37). The models depend heavily on this conversion-derived signal, which must be considered before real-time deployment.

# ## 14. Limitations and future improvements
# **Limitations**
# - **Single source:** one retailer over one year (2017-2018 Google Analytics logs). Behaviour on other sites or in other years may differ; no external validation set is available.
# - **`PageValues` dependence:** the best scores rely on a conversion-derived metric that may not be available early in a live session.
# - **Aggregated sessions:** the data summarise whole sessions. There is no click sequence, no product, price or cart information, and no exact timestamp, so the model cannot make *early* predictions part-way through a visit.
# - **Random split:** the split is stratified and random, not time-based, because the dataset has no dates. Seasonal drift between months is therefore not tested.
# - **Calibration:** XGBoost's probabilities are not calibrated (Section 8.4).
# 
# **Future improvements**
# 1. **External / temporal validation** on data from another period or retailer.
# 2. **Sequence models** (LSTM/Transformer) on raw clickstreams to predict intent early in the session.
# 3. **Cost-sensitive thresholds** derived from real business costs (value of a sale vs cost of an offer).
# 4. **Probability calibration** (isotonic or Platt scaling) and **stacking** of the three ensembles.
# 5. **Deployment** as a real-time scoring API with monitoring for drift, and features that can be computed live in place of `PageValues`.
