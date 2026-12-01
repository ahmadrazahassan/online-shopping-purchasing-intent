"""All figures used in the notebook, report and presentation.

Each function draws one figure, saves it to Results/figures/<name>.png and
returns the matplotlib Figure so the notebook can display it inline.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from . import config

CLASS_COLORS = {0: "#4C72B0", 1: "#DD8452"}
CLASS_LABELS = {0: "No purchase", 1: "Purchase"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.labelsize": 10.5})


def _save(fig, name: str):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    return fig


# ---------------------------------------------------------------------------
# Exploratory data analysis
# ---------------------------------------------------------------------------
def target_distribution(df: pd.DataFrame):
    counts = df[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([CLASS_LABELS[i] for i in counts.index], counts.values,
                  color=[CLASS_COLORS[i] for i in counts.index], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 120,
                f"{value:,}\n({value / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Number of sessions")
    ax.set_title("Target distribution (Revenue)")
    return _save(fig, "eda_01_target_distribution")


def numeric_histograms(df: pd.DataFrame):
    cols = config.NUMERIC_FEATURES
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
    for ax, col in zip(axes.ravel(), cols):
        ax.hist(df[col], bins=40, color="#4C72B0", edgecolor="white")
        skew = df[col].skew()
        ax.set_title(f"{col}\nskew = {skew:.2f}", fontsize=10)
        ax.set_yscale("log")
        ax.set_ylabel("count (log)" if col in (cols[0], cols[5]) else "")
    fig.suptitle("Raw distributions of numeric features (y-axis log scale)", fontweight="bold")
    return _save(fig, "eda_02_numeric_histograms")


def log_density_by_class(df: pd.DataFrame):
    cols = ["Administrative", "ProductRelated", "ProductRelated_Duration",
            "PageValues", "ExitRates", "BounceRates"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, col in zip(axes.ravel(), cols):
        values = np.log1p(df[col]) if col not in ("ExitRates", "BounceRates") else df[col]
        for cls in (0, 1):
            sns.kdeplot(values[df[config.TARGET] == cls], ax=ax, fill=True, alpha=0.35,
                        color=CLASS_COLORS[cls], label=CLASS_LABELS[cls], common_norm=False,
                        warn_singular=False)
        ax.set_xlabel(f"log1p({col})" if col not in ("ExitRates", "BounceRates") else col)
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("Feature distributions by outcome (after log1p for skewed features)",
                 fontweight="bold")
    return _save(fig, "eda_03_density_by_class")


def boxplots_by_target(df: pd.DataFrame):
    cols = ["PageValues", "ProductRelated", "ProductRelated_Duration",
            "Administrative", "ExitRates", "BounceRates"]
    fig, axes = plt.subplots(1, 6, figsize=(19, 4.6))
    plot_df = df.assign(Outcome=df[config.TARGET].map(CLASS_LABELS))
    for ax, col in zip(axes, cols):
        sns.boxplot(data=plot_df, x="Outcome", y=col, hue="Outcome", ax=ax, legend=False,
                    palette={CLASS_LABELS[k]: v for k, v in CLASS_COLORS.items()},
                    order=["No purchase", "Purchase"], fliersize=1.5)
        if col not in ("ExitRates", "BounceRates"):
            ax.set_yscale("symlog")
        ax.set_title(col, fontsize=10.5)
        ax.set_xlabel("")
    fig.suptitle("Box plots by outcome (symlog scale for count/value features)",
                 fontweight="bold")
    return _save(fig, "eda_04_boxplots_by_target")


def correlation_heatmap(df: pd.DataFrame):
    cols = config.NUMERIC_FEATURES + ["Weekend", config.TARGET]
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, linewidths=0.5, annot_kws={"size": 8},
                cbar_kws={"shrink": 0.75, "label": "Spearman rho"}, ax=ax)
    ax.set_title("Spearman correlation matrix (numeric features and target)")
    return _save(fig, "eda_05_correlation_heatmap")


def _rate_plot(ax, df, col, order=None, top=None, rotate=0):
    stats = df.groupby(col)[config.TARGET].agg(["mean", "size"])
    if top:
        stats = stats.sort_values("size", ascending=False).head(top)
    if order:
        stats = stats.reindex([o for o in order if o in stats.index])
    x = [str(i) for i in stats.index]
    ax.bar(x, stats["size"], color="#c9d6ea", label="Sessions")
    ax.set_ylabel("Sessions")
    ax.tick_params(axis="x", rotation=rotate)
    ax2 = ax.twinx()
    ax2.plot(x, stats["mean"] * 100, color="#DD8452", marker="o", lw=2, label="Purchase rate")
    ax2.axhline(df[config.TARGET].mean() * 100, color="grey", ls="--", lw=1)
    ax2.set_ylabel("Purchase rate (%)")
    ax2.grid(False)
    ax.set_title(f"{col}: volume and purchase rate")


def categorical_purchase_rates(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    _rate_plot(axes[0, 0], df, "Month", order=config.MONTH_ORDER)
    _rate_plot(axes[0, 1], df, "VisitorType", rotate=10)
    _rate_plot(axes[0, 2], df, "Weekend")
    _rate_plot(axes[1, 0], df, "TrafficType", top=10)
    _rate_plot(axes[1, 1], df, "SpecialDay")
    _rate_plot(axes[1, 2], df, "Region")
    fig.suptitle("Categorical / contextual features vs purchase rate "
                 "(dashed line = overall rate)", fontweight="bold")
    return _save(fig, "eda_06_categorical_purchase_rates")


def pagevalues_relationship(df: pd.DataFrame):
    bins = [-0.001, 0, 10, 25, 50, np.inf]
    labels = ["0", "(0, 10]", "(10, 25]", "(25, 50]", "> 50"]
    binned = pd.cut(df["PageValues"], bins=bins, labels=labels)
    stats = df.groupby(binned, observed=False)[config.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(stats.index.astype(str), stats["mean"] * 100, color="#DD8452")
    for bar, (rate, n) in zip(bars, stats.values):
        ax.text(bar.get_x() + bar.get_width() / 2, rate * 100 + 1.5,
                f"{rate:.1%}\nn={int(n):,}", ha="center", fontsize=9)
    ax.set_ylim(0, stats["mean"].max() * 100 * 1.25)
    ax.set_xlabel("PageValues range")
    ax.set_ylabel("Purchase rate (%)")
    ax.set_title("Purchase rate by PageValues")
    return _save(fig, "eda_07_pagevalues_purchase_rate")


def bounce_exit_scatter(df: pd.DataFrame, random_state: int = config.RANDOM_STATE):
    sample = df.sample(n=min(5000, len(df)), random_state=random_state)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for cls in (0, 1):
        part = sample[sample[config.TARGET] == cls]
        ax.scatter(part["BounceRates"], part["ExitRates"], s=8, alpha=0.45,
                   color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
    ax.set_xlabel("BounceRates")
    ax.set_ylabel("ExitRates")
    ax.set_title("BounceRates vs ExitRates (5,000-session sample)")
    ax.legend()
    return _save(fig, "eda_08_bounce_vs_exit")


def outlier_summary_plot(outliers: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    plot_df = outliers.reset_index().melt(id_vars="Feature",
                                          value_vars=["Outlier % (no purchase)",
                                                      "Outlier % (purchase)"],
                                          var_name="Group", value_name="Percent")
    sns.barplot(data=plot_df, x="Feature", y="Percent", hue="Group", ax=ax,
                palette=[CLASS_COLORS[0], CLASS_COLORS[1]])
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    ax.set_ylabel("% of sessions flagged (1.5 x IQR rule)")
    ax.set_xlabel("")
    ax.set_title("IQR outliers per feature, by outcome")
    return _save(fig, "eda_09_outliers_by_class")


# ---------------------------------------------------------------------------
# Model results
# ---------------------------------------------------------------------------
def tuning_effect(cv_table: pd.DataFrame):
    """Grouped bars: default vs tuned 5-fold CV PR-AUC (mean +- std)."""
    names = [m for m in config.MODEL_ORDER if m in cv_table.index and m != "Dummy (Baseline)"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - 0.2, cv_table.loc[names, "Default CV PR-AUC"], 0.4,
           yerr=cv_table.loc[names, "Default CV PR-AUC std"], label="Default", color="#b0b0b0",
           capsize=3)
    ax.bar(x + 0.2, cv_table.loc[names, "Tuned CV PR-AUC"], 0.4,
           yerr=cv_table.loc[names, "Tuned CV PR-AUC std"], label="Tuned", color="#2ca02c",
           capsize=3)
    ax.axhline(cv_table.loc["Dummy (Baseline)", "Tuned CV PR-AUC"], ls="--", color="grey",
               label="Dummy baseline")
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel("5-fold CV PR-AUC (training set)")
    ax.set_ylim(0, 1)
    ax.set_title("Effect of hyper-parameter tuning (training-set cross-validation)")
    ax.legend(loc="upper left", ncols=3)
    return _save(fig, "res_01_tuning_effect")


def metric_comparison(test_table: pd.DataFrame,
                      metrics=("Precision", "Recall", "F1", "ROC-AUC", "PR-AUC")):
    names = [m for m in config.MODEL_ORDER if m in test_table.index]
    plot_df = (test_table.loc[names, list(metrics)].reset_index()
               .rename(columns={"index": "Model"})
               .melt(id_vars="Model", var_name="Metric", value_name="Score"))
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax,
                palette=[config.MODEL_COLORS[m] for m in names])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_title("Test-set performance of all models (tuned, F1-optimal threshold)")
    ax.legend(ncols=4, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    return _save(fig, "res_02_metric_comparison")


def roc_curves(y_test, probas: dict):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, color=config.MODEL_COLORS[name], lw=2 if name != "Dummy (Baseline)" else 1,
                ls="--" if name == "Dummy (Baseline)" else "-",
                label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
    ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves (test set)")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, "res_03_roc_curves")


def pr_curves(y_test, probas: dict):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, proba in probas.items():
        label = f"{name} (AP = {average_precision_score(y_test, proba):.3f})"
        if np.unique(proba).size == 1:
            # A constant-score model (the Dummy baseline) has precision = prevalence at every
            # recall level, so it is drawn as a horizontal reference line.
            ax.axhline(np.mean(y_test), color=config.MODEL_COLORS[name], lw=1, ls="--", label=label)
            continue
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ax.plot(recall, precision, color=config.MODEL_COLORS[name], lw=2, label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, "res_04_pr_curves")


def confusion_matrices(y_test, predictions: dict):
    names = list(predictions)
    ncols = 4
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, names):
        cm = confusion_matrix(y_test, predictions[name], labels=[0, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        annot = np.array([[f"{cm[i, j]:,}\n({pct[i, j]:.1%})" for j in range(2)] for i in range(2)])
        sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                    xticklabels=["No purchase", "Purchase"],
                    yticklabels=["No purchase", "Purchase"])
        ax.set_title(name, fontsize=10.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the test set (row-normalised %)", fontweight="bold")
    return _save(fig, "res_05_confusion_matrices")


def cv_fold_boxplot(fold_scores: pd.DataFrame):
    order = [m for m in config.MODEL_ORDER if m in fold_scores.columns]
    long = fold_scores[order].melt(var_name="Model", value_name="PR-AUC")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    sns.boxplot(data=long, x="Model", y="PR-AUC", hue="Model", legend=False, ax=ax,
                palette=[config.MODEL_COLORS[m] for m in order], order=order)
    sns.stripplot(data=long, x="Model", y="PR-AUC", order=order, color="black", size=3, ax=ax)
    ax.tick_params(axis="x", rotation=15)
    ax.set_xlabel("")
    ax.set_title("Repeated stratified CV (5 folds x 3 repeats) PR-AUC of tuned models")
    return _save(fig, "res_06_cv_fold_boxplot")


def threshold_curve(y_true, proba, chosen: float, model_name: str):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(thresholds, precision[:-1], label="Precision", color="#1f77b4")
    ax.plot(thresholds, recall[:-1], label="Recall", color="#d62728")
    ax.plot(thresholds, f1, label="F1", color="#2ca02c", lw=2.2)
    ax.axvline(chosen, color="black", ls="--", label=f"Chosen threshold = {chosen:.3f}")
    ax.axvline(0.5, color="grey", ls=":", label="Default 0.5")
    ax.set_xlabel("Decision threshold on P(purchase)")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold selection on training out-of-fold predictions\n({model_name})")
    ax.legend(fontsize=8.5)
    return _save(fig, "res_07_threshold_selection")


def calibration_plot(y_test, probas: dict):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, proba in probas.items():
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", ms=4, color=config.MODEL_COLORS[name], label=name)
    ax.plot([0, 1], [0, 1], ls=":", color="black", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed purchase rate")
    ax.set_title("Calibration (reliability) curves - test set")
    ax.legend(fontsize=8)
    return _save(fig, "res_08_calibration")


def importance_bar(importance: pd.DataFrame, title: str, name: str, value_col="Importance",
                   std_col="Std", xlabel="Mean decrease in PR-AUC when shuffled"):
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top[value_col], xerr=top[std_col] if std_col in top else None,
            color="#2ca02c", capsize=3)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return _save(fig, name)


def lr_coefficients(coefs: pd.Series):
    top = pd.concat([coefs.nlargest(10), coefs.nsmallest(10)]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index, top.values, color=["#d62728" if v < 0 else "#2ca02c" for v in top.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient (change in log-odds of purchase per 1 SD / category)")
    ax.set_title("Logistic Regression: 10 most positive and negative coefficients")
    return _save(fig, "res_10_lr_coefficients")


def ablation_plot(ablation: pd.DataFrame):
    names = [m for m in config.MODEL_ORDER if m in ablation.index]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(x - 0.2, ablation.loc[names, "PR-AUC (all features)"], 0.4, label="All features",
           color="#2ca02c")
    ax.bar(x + 0.2, ablation.loc[names, "PR-AUC (no PageValues)"], 0.4,
           label="Without PageValues / HasPageValue", color="#ff7f0e")
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, 1)
    ax.set_title("Sensitivity analysis: removing PageValues")
    ax.legend()
    return _save(fig, "res_12_pagevalues_ablation")


def learning_curve_plot(sizes, train_scores, val_scores, model_name):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for scores, label, color in ((train_scores, "Training", "#1f77b4"),
                                 (val_scores, "Cross-validation", "#d62728")):
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, marker="o", label=label, color=color)
        ax.fill_between(sizes, mean - std, mean + std, alpha=0.15, color=color)
    ax.set_xlabel("Number of training sessions")
    ax.set_ylabel("PR-AUC")
    ax.set_title(f"Learning curve - {model_name}")
    ax.legend()
    return _save(fig, "res_13_learning_curve")


def probability_distribution(y_test, proba, threshold, model_name):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for cls in (0, 1):
        ax.hist(np.asarray(proba)[np.asarray(y_test) == cls], bins=40, alpha=0.6,
                color=CLASS_COLORS[cls], label=f"Actual: {CLASS_LABELS[cls]}", density=True)
    ax.axvline(threshold, color="black", ls="--", label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Predicted P(purchase)")
    ax.set_ylabel("Density")
    ax.set_title(f"Predicted probability by actual outcome - {model_name}")
    ax.legend()
    return _save(fig, "res_14_probability_distribution")


# ---------------------------------------------------------------------------
# Methodology diagram
# ---------------------------------------------------------------------------
def workflow_diagram():
    """Flowchart of the experimental protocol (used in the report and slides)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    steps = [
        ("1. UCI dataset\n12,330 sessions, 17 features", "#dbe9f6"),
        ("2. Cleaning\ntype fixes, 125 duplicates removed", "#dbe9f6"),
        ("3. EDA\ndistributions, outliers,\ncorrelations, statistical tests", "#dbe9f6"),
        ("4. Stratified split\n70 % train / 30 % test\n(test set locked away)", "#fde6d2"),
        ("5. Leakage-safe pipeline\nfeature engineering, log1p,\nscaling, one-hot encoding", "#e3f1dc"),
        ("6. Baseline + 6 models\nRandomizedSearchCV,\n5-fold CV, PR-AUC", "#e3f1dc"),
        ("7. Decision threshold\nmax F1 on training\nout-of-fold predictions", "#e3f1dc"),
        ("8. Final test (once)\nmetrics, bootstrap CIs,\nMcNemar test", "#fde6d2"),
        ("9. Interpretation\npermutation, SHAP,\nablation, error analysis", "#efe1f3"),
    ]
    w, h, gap = 2.6, 1.25, 0.45
    # first row runs left-to-right, second row runs right-to-left (snake layout)
    positions = ([(i * (w + gap), 2.0) for i in range(5)]
                 + [((4 - i) * (w + gap), 0.2) for i in range(4)])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set_xlim(-0.1, 5 * (w + gap))
    ax.set_ylim(0, 3.5)
    ax.axis("off")
    for (text, color), (x, y) in zip(steps, positions):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="#555555", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)
    for i in range(len(steps) - 1):
        (x1, y1), (x2, y2) = positions[i], positions[i + 1]
        if y1 == y2 and x2 > x1:
            start, end = (x1 + w, y1 + h / 2), (x2, y2 + h / 2)
        elif y1 == y2:
            start, end = (x1, y1 + h / 2), (x2 + w, y2 + h / 2)
        else:
            start, end = (x1 + w / 2, y1), (x2 + w / 2, y2 + h)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16,
                                     color="#333333", lw=1.4))
    ax.set_title("Experimental workflow (leakage-safe protocol)", fontweight="bold")
    return _save(fig, "fig_00_workflow")
