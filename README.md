# Online Shopper Purchase Prediction

**Comparative Analysis of Machine Learning Models for Predicting Online Shopping Purchase Intention**

- **Course:** Introduction to Machine Learning, The University of Lahore, Lahore, Pakistan
- **Group:** **Ahmad Raza Hassan** (SAP ID 70148590, 70148590@student.uol.edu.pk) · **Abdul Rehman Ch** (SAP ID 70149114, 70149114@student.uol.edu.pk)

---

## 1. Problem
Only **15.6 %** of visits to the online store in this dataset end in a purchase. This project predicts, from a session's browsing behaviour and context, **whether the session ends in a purchase** (`Revenue = 1`). It is a supervised **binary classification** problem on **imbalanced** tabular data.

| Item | Value |
|---|---|
| Target | `Revenue` (1 = purchase, 0 = no purchase) |
| Inputs | 17 features: page counts and durations, Google Analytics metrics (BounceRates, ExitRates, PageValues), SpecialDay, Month, OS, Browser, Region, TrafficType, VisitorType, Weekend |
| Primary metric | PR-AUC (average precision), plus F1, recall, precision, specificity, MCC, ROC-AUC |

**Project questions**
1. Can session-level browsing behaviour predict a purchase clearly better than a naive baseline?
2. Which ML model performs best on imbalance-aware metrics?
3. Which features matter most, and how much does performance depend on `PageValues`?

## 2. Dataset
**UCI Online Shoppers Purchasing Intention Dataset** (id 468), Sakar & Kastro, 2018, CC BY 4.0
<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>, DOI [10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q)

- **Size:** 12,330 sessions × 17 features + target, so the requirements (≥ 10,000 rows, ≥ 10 features) are met.
- **Quality:** no missing values. 125 exact duplicates (one-page bounce sessions) are removed before splitting, leaving 12,205 sessions.
- **Provenance:** copies from Kaggle and OpenML were verified to be identical to the UCI file. See `Dataset/Data_Provenance_Check.txt`.

## 3. Repository structure
```
ml-project/
├── Code/
│   ├── ML_Project.ipynb          <- main notebook (executed, with outputs and interpretations)
│   ├── ML_Project.html           <- same notebook as HTML (open in any browser)
│   ├── requirements.txt
│   └── Python_Files/
│       ├── shopper/              <- reusable package
│       │   ├── config.py         paths, seed, column groups
│       │   ├── data.py           loading (auto-download from UCI) + cleaning
│       │   ├── features.py       leakage-free feature engineering transformer
│       │   ├── models.py         preprocessing pipeline, models, search spaces
│       │   ├── evaluation.py     metrics, threshold selection, bootstrap CIs, McNemar
│       │   └── plots.py          every figure used in the notebook/report/slides
│       ├── ML_Project_pipeline.py  <- the notebook exported as a plain Python script
│       └── run_notebook.py       <- runs the notebook from the command line (used by Run_Project.bat)
├── Dataset/
│   ├── online_shoppers_intention.csv
│   ├── Dataset_Information.txt
│   └── Data_Provenance_Check.txt
├── Results/
│   ├── figures/                  <- 24 PNG figures (EDA + results)
│   ├── tables/                   <- every result table as CSV/JSON
│   └── models/                   <- final_model.joblib + metadata JSON
├── Report/
│   ├── ML_Project_Report.pdf     <- IEEE-format report
│   ├── ML_Project_Report.docx
│   └── turnitin-results/         <- Turnitin similarity report and AI writing report (PDF)
├── Presentation/
│   └── ML_Project_Presentation.pptx   <- 15 slides with speaker notes
├── Run_Project.bat               <- double-click to set up and run everything (Windows)
├── README.md
└── Links.txt
```

## 4. How to run (Windows)
**Easiest:** double-click **`Run_Project.bat`** in the project folder. The first time, it creates a Python environment and installs the libraries (needs internet, a few minutes). After that it shows a menu:

| Option | What it does | Time |
|---|---|---|
| 1 | Opens the notebook in Jupyter (for the demo or viva); then use *Kernel → Restart & Run All* | depends on you |
| 2 | Quick run of the whole project using the saved tuned settings | about 3 to 4 min |
| 3 | Full run, including the hyperparameter search | about 7 min or more |

Options 2 and 3 regenerate every figure and table in `Results/` and print the final test results.
Requirement: Python 3.11 or newer from python.org (tick *Add python.exe to PATH* during installation).

**Manual alternative:**
```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r Code/requirements.txt
jupyter notebook Code/ML_Project.ipynb
```
In the notebook, set `RUN_SEARCH = False` in the first code cell to skip the hyperparameter search and reload the saved tuned settings.

## 5. Methodology
1. **Data understanding and cleaning:** types, missing values, duplicates and descriptive statistics.
2. **EDA:** target imbalance, histograms, densities by class, box plots, IQR outlier analysis, Spearman correlation, purchase rates by category, and Mann-Whitney / chi-square tests with effect sizes.
3. **Preprocessing** (inside a scikit-learn `Pipeline`, so it is re-fitted on every training fold and never sees test data):
   - 5 engineered features;
   - `log1p` + standardisation for skewed features;
   - one-hot encoding with rare categories grouped.
4. **Split:** stratified 70 % / 30 % (8,543 / 3,662 sessions), with `random_state = 42`.
5. **Models:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbours, Gradient Boosting and XGBoost.
6. **Tuning:** `RandomizedSearchCV` (40 configurations × 5 stratified folds, optimising PR-AUC). Default and tuned CV scores are compared on the same folds.
7. **Decision threshold:** maximises F1 on 5-fold *out-of-fold training* predictions, then is frozen.
8. **Final test** (used exactly once):
   - all metrics, confusion matrices, ROC/PR curves and calibration;
   - 95 % bootstrap confidence intervals, McNemar tests and repeated 5×3 CV.
9. **Interpretation:** permutation importance, SHAP, LR coefficients, error analysis, a `PageValues` ablation study and a learning curve.

## 6. Results (test set, 3,662 unseen sessions)
| Model | Precision | Recall | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (baseline) | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.156 |
| Logistic Regression | 0.626 | 0.719 | 0.669 | 0.605 | 0.919 | 0.700 |
| Decision Tree | 0.603 | 0.750 | 0.668 | 0.604 | 0.914 | 0.685 |
| **Random Forest (selected)** | 0.635 | 0.726 | 0.677 | 0.614 | 0.928 | 0.740 |
| K-Nearest Neighbours | 0.588 | 0.755 | 0.661 | 0.596 | 0.909 | 0.699 |
| Gradient Boosting | 0.632 | 0.736 | 0.680 | 0.618 | 0.933 | 0.741 |
| XGBoost | 0.661 | 0.720 | 0.690 | 0.630 | 0.934 | 0.750 |

**Key findings**
- **Q1:** every model clearly beats the baseline. The selected Random Forest reaches PR-AUC 0.740 (4.7× the baseline) and finds 72.6 % of buyers while correctly ignoring 92.3 % of non-buyers.
- **Q2:** the three tree ensembles are best and **statistically tied** (overlapping bootstrap CIs, repeated CV). Random Forest was chosen by a rule fixed in advance (highest training CV PR-AUC). XGBoost has the best test F1 (0.690).
- **Q3:** `PageValues` dominates, followed by seasonality (November), exit and bounce behaviour, product-page engagement and visitor type. Removing `PageValues` roughly halves PR-AUC (0.74 → 0.37), which matches Ding (2026).
- Choosing the decision threshold on training data raised the Random Forest's recall by 14.5 percentage points.

## 7. Reproducibility
- Fixed seed (`42`) for every split, fold, search and model, so re-running the notebook gives identical numbers.
- Exact library versions are in `Code/requirements.txt` and `Results/tables/environment.json` (Python 3.14.6, scikit-learn 1.9.1, XGBoost 3.4.1).
- Hyper-parameters: `Results/tables/best_params.json`. Final model with threshold and metadata: `Results/models/`.
- The saved model is a pickled pipeline. Load it only from this trusted project (`joblib.load`), with `Code/Python_Files` on the Python path so that `shopper.features` can be imported.

## 8. References
The 29 IEEE references (each verified against Crossref, 6 of them from 2026) are listed in `Report/ML_Project_Report.pdf`.
