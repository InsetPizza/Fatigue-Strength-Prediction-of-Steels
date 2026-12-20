"""End-to-end reproducible training, validation, interpretation, and artifact export.

Usage:
    python src/train.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.evaluate import (
    compute_metrics,
    compute_slice_error_table,
    evaluate_conformal_intervals_grouped,
    evaluate_model_cv,
    evaluate_nested_group_cv,
    evaluate_quantile_gbr_intervals,
    make_repeated_group_splits,
    make_repeated_random_splits,
)
from src.features import (
    ALL_FEATURE_COLS,
    COMP_COLS,
    ENGINEERED_FEATURE_COLS,
    FEATURE_METADATA,
    GROUP_COL,
    INCLUSION_COLS,
    RANDOM_SEED,
    RAW_FEATURE_COLS,
    TARGET_COL,
    compute_feature_ranges,
    engineer_features,
    infer_process_family,
    infer_steel_grade_family,
    prepare_dataset,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

FIGURES_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"

PALETTE_PROCESS = {
    "Normalized-only": "#6c757d",
    "Q&T Standard": "#1f77b4",
    "Q&T Low-Temp (Spring)": "#ff7f0e",
    "Carburized": "#d62728",
}


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


def get_base_models(seed: int = RANDOM_SEED) -> Dict[str, Any]:
    """Return dictionary of untuned baseline and tree/kernel/neural models."""
    return {
        "Mean Baseline": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))]),
        "Lasso": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=1.0, max_iter=10000, random_state=seed))]),
        "SVR (RBF)": Pipeline([("scaler", StandardScaler()), ("model", SVR(C=200.0, epsilon=10.0, kernel="rbf"))]),
        "MLP (Small)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        alpha=0.1,
                        max_iter=2000,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=None,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=seed,
            n_jobs=4,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=4,
            subsample=0.85,
            random_state=seed,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ),
    }


def get_tuning_specs(seed: int = RANDOM_SEED) -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
    """Return estimator and hyperparameter grids for nested GroupKFold tuning."""
    return {
        "Ridge": (
            Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            {"model__alpha": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]},
        ),
        "SVR (RBF)": (
            Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {
                "model__C": [50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0],
                "model__gamma": ["scale", 0.01, 0.02, 0.05, 0.1],
                "model__epsilon": [1.0, 5.0, 10.0, 20.0],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=seed, n_jobs=4),
            {
                "n_estimators": [150, 250, 350],
                "max_depth": [None, 8, 12, 16],
                "min_samples_split": [2, 4, 6],
                "min_samples_leaf": [1, 2, 3],
                "max_features": ["sqrt", 0.5, 0.7, 1.0],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=seed),
            {
                "n_estimators": [150, 250, 350],
                "learning_rate": [0.02, 0.04, 0.06, 0.08],
                "max_depth": [2, 3, 4],
                "min_samples_leaf": [2, 4, 6],
                "subsample": [0.75, 0.85, 1.0],
                "max_features": ["sqrt", 0.7, 1.0],
            },
        ),
        "XGBoost": (
            XGBRegressor(random_state=seed, n_jobs=1, tree_method="hist", verbosity=0),
            {
                "n_estimators": [150, 250, 350],
                "learning_rate": [0.03, 0.05, 0.08],
                "max_depth": [2, 3, 4],
                "min_child_weight": [1, 2, 4],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.65, 0.8, 0.95],
                "reg_alpha": [0.0, 0.1, 0.5],
                "reg_lambda": [0.5, 1.0, 3.0],
            },
        ),
        "LightGBM": (
            LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1, subsample_freq=1),
            {
                "n_estimators": [150, 250, 350],
                "learning_rate": [0.03, 0.05, 0.08],
                "num_leaves": [7, 11, 15, 23],
                "max_depth": [-1, 3, 4, 6],
                "min_child_samples": [5, 10, 15, 20],
                "subsample": [0.75, 0.85, 1.0],
                "colsample_bytree": [0.65, 0.8, 0.95],
                "reg_alpha": [0.0, 0.1, 0.5],
                "reg_lambda": [0.5, 1.0, 3.0],
            },
        ),
    }


def make_tuned_builder(base_est: Any, param_dist: Dict[str, List[Any]], n_iter: int = 20, inner_splits: int = 4):
    """Build a nested-CV fitting function using RandomizedSearchCV + inner GroupKFold."""

    def _fit_inner(
        X_train: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray, seed: int
    ) -> Tuple[Any, Dict[str, Any]]:
        inner_cv = GroupKFold(n_splits=inner_splits)
        search = RandomizedSearchCV(
            estimator=clone(base_est),
            param_distributions=param_dist,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_dist.values()]))),
            scoring="neg_root_mean_squared_error",
            cv=inner_cv,
            random_state=seed,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=groups_train)
        return search.best_estimator_, search.best_params_

    return _fit_inner


def plot_eda(df: pd.DataFrame) -> None:
    """Create EDA figures saved under figures/."""
    # 1. Target distribution by process family
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.histplot(df[TARGET_COL], bins=28, kde=True, color="#1f77b4", edgecolor="white", ax=axes[0])
    axes[0].axvline(df[TARGET_COL].mean(), color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean: {df[TARGET_COL].mean():.1f} MPa")
    axes[0].axvline(df[TARGET_COL].median(), color="#2ca02c", linestyle="-.", linewidth=1.6, label=f"Median: {df[TARGET_COL].median():.1f} MPa")
    axes[0].set_title("Distribution of Rotating-Bending Fatigue Strength", fontweight="bold")
    axes[0].set_xlabel("Fatigue Strength (MPa)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    order = ["Normalized-only", "Q&T Standard", "Q&T Low-Temp (Spring)", "Carburized"]
    sns.boxplot(data=df, x="process_family", y=TARGET_COL, order=order, palette=PALETTE_PROCESS, ax=axes[1], showfliers=False)
    sns.stripplot(data=df, x="process_family", y=TARGET_COL, order=order, color="black", alpha=0.35, size=3.2, ax=axes[1])
    axes[1].set_title("Fatigue Strength by Heat-Treatment Route", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Fatigue Strength (MPa)")
    axes[1].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Spearman correlation heatmap (key raw + engineered + target)
    corr_cols = [
        "Fatigue",
        "TT",
        "Tt",
        "HJP",
        "CT",
        "Ct",
        "DT",
        "TCr",
        "C",
        "Si",
        "Mn",
        "Cr",
        "Ni",
        "Mo",
        "CE",
        "total_alloy",
        "RedRatio",
        "dA",
        "dC",
        "total_inclusions",
        "is_carburized",
    ]
    corr = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        annot_kws={"size": 7.5},
        square=True,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix (Key Features & Fatigue Strength)", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Feature distributions (key composition & process variables)
    dist_cols = ["C", "Mn", "Cr", "Ni", "Mo", "Si", "TT", "HJP", "CE", "total_inclusions", "RedRatio", "NT"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2))
    for ax, col in zip(axes.ravel(), dist_cols):
        sns.histplot(df[col], bins=22, color="#2b5c8f", edgecolor="white", ax=ax)
        ax.set_title(FEATURE_METADATA.get(col, {}).get("label", col), fontsize=9.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Distributions of Key Composition, Processing, and Engineered Features (n = 437)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Pairplot of Fatigue + top 4 correlated raw features
    top_raw = (
        df[RAW_FEATURE_COLS]
        .corrwith(df[TARGET_COL], method="spearman")
        .abs()
        .sort_values(ascending=False)
        .head(4)
        .index.tolist()
    )
    pair_df = df[[TARGET_COL] + top_raw + ["process_family"]].copy()
    g = sns.pairplot(
        pair_df,
        hue="process_family",
        palette=PALETTE_PROCESS,
        corner=True,
        diag_kind="hist",
        plot_kws={"alpha": 0.65, "s": 24, "edgecolor": "none"},
    )
    g.fig.suptitle(f"Pairplot: Fatigue vs Top 4 Spearman-Correlated Raw Features ({', '.join(top_raw)})", y=1.02, fontweight="bold")
    g.savefig(FIGURES_DIR / "eda_pairplot.png", bbox_inches="tight")
    plt.close(g.fig)


def plot_leakage_comparison(df_comp: pd.DataFrame) -> None:
    """Visualize Random KFold vs GroupKFold R2 and MAE inflation."""
    plot_df = df_comp[df_comp["Model"] != "Mean Baseline"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    y_pos = np.arange(len(plot_df))
    h = 0.36

    # R2
    axes[0].barh(y_pos + h / 2, plot_df["Random_R2_mean"], height=h, xerr=plot_df["Random_R2_std"], color="#e07a5f", label="Random KFold (Leaks Heats)", capsize=2.5)
    axes[0].barh(y_pos - h / 2, plot_df["Group_R2_mean"], height=h, xerr=plot_df["Group_R2_std"], color="#3d405b", label="GroupKFold (Honest, by Composition)", capsize=2.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["Model"])
    axes[0].set_xlabel("R² (mean ± std across 25 folds)")
    axes[0].set_title("R²: Random KFold vs Composition GroupKFold", fontweight="bold")
    axes[0].set_xlim(min(0.4, plot_df["Group_R2_mean"].min() - 0.1), 1.02)
    axes[0].invert_yaxis()

    # MAE
    axes[1].barh(y_pos + h / 2, plot_df["Random_MAE_mean"], height=h, xerr=plot_df["Random_MAE_std"], color="#e07a5f", label="Random KFold (Leaks Heats)", capsize=2.5)
    axes[1].barh(y_pos - h / 2, plot_df["Group_MAE_mean"], height=h, xerr=plot_df["Group_MAE_std"], color="#3d405b", label="GroupKFold (Honest, by Composition)", capsize=2.5)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(plot_df["Model"])
    axes[1].set_xlabel("MAE (MPa, mean ± std across 25 folds)")
    axes[1].set_title("MAE: Random KFold vs Composition GroupKFold", fontweight="bold")
    axes[1].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.96), fontsize=9.5)
    fig.suptitle("Data Leakage Demonstration: Random KFold Overestimates Generalization to Unseen Steel Heats", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIGURES_DIR / "leakage_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_actual_residuals(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    r2_mean: float,
    mae_mean: float,
    rmse_mean: float,
) -> None:
    """Create a 2x2 diagnostic figure: Pred vs Actual, Residuals, Hist, Residuals by Family."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.8))

    # Top-left: Pred vs Actual
    ax = axes[0, 0]
    for fam, color in PALETTE_PROCESS.items():
        m = (df_meta["process_family"] == fam).values
        ax.scatter(y_true[m], y_pred[m], c=color, label=f"{fam} (n={m.sum()})", alpha=0.78, s=36, edgecolor="white", linewidth=0.4)
    lims = [min(y_true.min(), y_pred.min()) - 25, max(y_true.max(), y_pred.max()) + 25]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="Ideal (y = ŷ)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Fatigue Strength (MPa)")
    ax.set_ylabel("Predicted Fatigue Strength (MPa)")
    ax.set_title(f"{model_name} — Nested GroupKFold OOF\nR² = {r2_mean:.3f} | MAE = {mae_mean:.1f} MPa | RMSE = {rmse_mean:.1f} MPa", fontweight="bold")
    ax.legend(fontsize=8)

    # Top-right: Residuals vs Predicted
    ax = axes[0, 1]
    for fam, color in PALETTE_PROCESS.items():
        m = (df_meta["process_family"] == fam).values
        ax.scatter(y_pred[m], residuals[m], c=color, alpha=0.78, s=34, edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="black", linestyle="--", linewidth=1.2)
    ax.axhline(residuals.std(ddof=1) * 2, color="#999999", linestyle=":", linewidth=1.0, label="±2σ residual band")
    ax.axhline(-residuals.std(ddof=1) * 2, color="#999999", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Predicted Fatigue Strength (MPa)")
    ax.set_ylabel("Residual: Actual − Predicted (MPa)")
    ax.set_title("Residuals vs Predicted (Heteroscedasticity Check)", fontweight="bold")
    ax.legend(fontsize=8)

    # Bottom-left: Residual distribution
    ax = axes[1, 0]
    sns.histplot(residuals, bins=26, kde=True, color="#2b5c8f", edgecolor="white", ax=ax)
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Residual: Actual − Predicted (MPa)")
    ax.set_ylabel("Count")
    ax.set_title(f"Residual Distribution (mean={residuals.mean():.1f}, std={residuals.std(ddof=1):.1f} MPa)", fontweight="bold")

    # Bottom-right: Absolute error by steel family
    ax = axes[1, 1]
    tmp = pd.DataFrame({"steel_family": df_meta["steel_family"].values, "abs_err": np.abs(residuals)})
    order = tmp.groupby("steel_family")["abs_err"].median().sort_values(ascending=False).index
    sns.boxplot(data=tmp, y="steel_family", x="abs_err", order=order, color="#8ecae6", showfliers=False, ax=ax)
    sns.stripplot(data=tmp, y="steel_family", x="abs_err", order=order, color="#023047", alpha=0.45, size=3, ax=ax)
    ax.set_xlabel("Absolute Error |Actual − Predicted| (MPa)")
    ax.set_ylabel("")
    ax.set_title("Absolute Error by Steel Chemistry Family", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual_residuals.png", bbox_inches="tight")
    plt.close(fig)


def plot_permutation_importance(perm_df: pd.DataFrame, model_name: str, top_k: int = 15) -> None:
    """Plot top-k out-of-fold permutation importances (mean ± std)."""
    sub = perm_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, 6.0))
    colors = ["#d62728" if f in ENGINEERED_FEATURE_COLS else "#2b5c8f" for f in sub["feature"]]
    ax.barh(sub["feature"], sub["importance_mean"], xerr=sub["importance_std"], color=colors, capsize=3)
    ax.set_xlabel("Permutation Importance (ΔRMSE in MPa when feature shuffled)")
    ax.set_title(f"Out-of-Fold Permutation Importance — Top {top_k} ({model_name})\n(Red = Metallurgy-Engineered Feature)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "permutation_importance.png", bbox_inches="tight")
    plt.close(fig)


def plot_shap_analysis(
    model: Any,
    X: pd.DataFrame,
    model_name: str,
) -> Tuple[np.ndarray, float, pd.DataFrame]:
    """Compute SHAP values and save summary beeswarm, bar, and dependence plots."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    expected_value = float(np.ravel(explainer.expected_value)[0])

    # Summary beeswarm
    plt.figure(figsize=(9.5, 6.8))
    shap.summary_plot(shap_values, X, max_display=16, show=False)
    plt.title(f"SHAP Summary Plot (Beeswarm) — {model_name}", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", bbox_inches="tight", dpi=300)
    plt.close()

    # Mean |SHAP| bar
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Dependence plots grid: C, TT, Cr, Mo, total_inclusions, HJP
    dep_features = ["C", "TT", "Cr", "Mo", "total_inclusions", "HJP"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.0))
    for ax, feat in zip(axes.ravel(), dep_features):
        if feat not in X.columns:
            continue
        f_idx = list(X.columns).index(feat)
        color_feat = "is_carburized" if feat in ["C", "TT", "HJP"] else "C"
        sc = ax.scatter(
            X[feat].values,
            shap_values[:, f_idx],
            c=X[color_feat].values,
            cmap="coolwarm",
            alpha=0.78,
            s=28,
            edgecolor="white",
            linewidth=0.3,
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(color_feat, fontsize=8)
        ax.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
        ax.set_xlabel(FEATURE_METADATA.get(feat, {}).get("label", feat), fontsize=9.5)
        ax.set_ylabel(f"SHAP value for {feat} (MPa)", fontsize=9)
        ax.set_title(f"SHAP Dependence: {feat}", fontweight="bold", fontsize=10.5)
    fig.suptitle(f"SHAP Dependence Plots — Checking Model Physics Against Metallurgy ({model_name})", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_dependence_grid.png", bbox_inches="tight")
    plt.close(fig)

    return shap_values, expected_value, shap_imp


def plot_uncertainty_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    coverage_mean: float,
    width_mean: float,
    method_label: str,
) -> None:
    """Plot sorted actual vs predicted fatigue strength with 90% prediction intervals."""
    order = np.argsort(y_true)
    yt = y_true[order]
    yp = y_pred[order]
    lo_s = lo[order]
    hi_s = hi[order]
    covered = (yt >= lo_s) & (yt <= hi_s)
    idx = np.arange(len(yt))

    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.fill_between(idx, lo_s, hi_s, color="#a8dadc", alpha=0.55, label=f"90% Prediction Interval (avg width = {width_mean:.1f} MPa)")
    ax.plot(idx, yp, color="#1d3557", linewidth=1.2, label="OOF Predicted Mean")
    ax.scatter(idx[covered], yt[covered], color="#2a9d8f", s=14, alpha=0.8, label=f"Actual — Inside Interval ({covered.sum()}/{len(yt)})")
    ax.scatter(idx[~covered], yt[~covered], color="#e63946", s=24, marker="x", label=f"Actual — Outside Interval ({(~covered).sum()}/{len(yt)})")
    ax.set_xlabel("Samples Sorted by Actual Fatigue Strength")
    ax.set_ylabel("Fatigue Strength (MPa)")
    ax.set_title(f"Uncertainty Quantification ({method_label})\nEmpirical GroupKFold Coverage = {coverage_mean*100:.1f}% (Nominal 90%)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "uncertainty_intervals.png", bbox_inches="tight")
    plt.close(fig)


def run_sensitivity_analysis(
    model: Any,
    df: pd.DataFrame,
    feature_cols: List[str],
    q_hat_90: float,
) -> Dict[str, Any]:
    """Sweep tempering temperature (TT) and total inclusion content for fixed compositions."""
    # Reference 1: Representative Cr-Mo (SCM440-type) Q&T steel
    scm_mask = (df["Cr"] >= 0.8) & (df["Mo"] >= 0.12) & (df["is_carburized"] == 0)
    scm_med = df.loc[scm_mask, COMP_COLS].median().to_dict()
    base_scm = {
        "NT": 870.0,
        "THT": 855.0,
        "THt": 30.0,
        "THQCr": 8.0,
        "CT": 30.0,
        "Ct": 0.0,
        "DT": 30.0,
        "Dt": 0.0,
        "QmT": 30.0,
        "TT": 600.0,
        "Tt": 60.0,
        "TCr": 24.0,
        "RedRatio": float(df.loc[scm_mask, "RedRatio"].median()),
        "dA": float(df.loc[scm_mask, "dA"].median()),
        "dB": float(df.loc[scm_mask, "dB"].median()),
        "dC": float(df.loc[scm_mask, "dC"].median()),
        **scm_med,
    }

    # Reference 2: Representative Plain Carbon (S45C-type) Q&T steel
    sc_mask = (df["Cr"] < 0.3) & (df["Ni"] < 0.3) & (df["Mo"] == 0) & (df["Si"] < 0.5) & (df["is_carburized"] == 0) & (df["Tt"] > 0)
    sc_med = df.loc[sc_mask, COMP_COLS].median().to_dict()
    base_sc = {
        "NT": 845.0,
        "THT": 845.0,
        "THt": 30.0,
        "THQCr": 24.0,
        "CT": 30.0,
        "Ct": 0.0,
        "DT": 30.0,
        "Dt": 0.0,
        "QmT": 30.0,
        "TT": 600.0,
        "Tt": 60.0,
        "TCr": 24.0,
        "RedRatio": float(df.loc[sc_mask, "RedRatio"].median()),
        "dA": float(df.loc[sc_mask, "dA"].median()),
        "dB": float(df.loc[sc_mask, "dB"].median()),
        "dC": float(df.loc[sc_mask, "dC"].median()),
        **sc_med,
    }

    # 1. Sweep TT (500 to 680 C — well within Q&T training domain, also show 420–680 C)
    tt_grid = np.linspace(430, 680, 60)

    def _predict_sweep_tt(base_dict: Dict[str, float]) -> np.ndarray:
        rows = []
        for tt in tt_grid:
            r = dict(base_dict)
            r["TT"] = float(tt)
            rows.append(r)
        sweep_df = engineer_features(pd.DataFrame(rows))
        return model.predict(sweep_df[feature_cols])

    pred_tt_scm = _predict_sweep_tt(base_scm)
    pred_tt_sc = _predict_sweep_tt(base_sc)

    # 2. Sweep total inclusions (0.0 to 0.16 area %, scaling dA/dB/dC proportionally using dataset mean ratios)
    inc_means = df[INCLUSION_COLS].mean()
    inc_ratios = (inc_means / inc_means.sum()).to_dict()
    inc_grid = np.linspace(0.0, 0.16, 50)

    def _predict_sweep_inc(base_dict: Dict[str, float]) -> np.ndarray:
        rows = []
        for tot in inc_grid:
            r = dict(base_dict)
            r["dA"] = float(tot * inc_ratios["dA"])
            r["dB"] = float(tot * inc_ratios["dB"])
            r["dC"] = float(tot * inc_ratios["dC"])
            rows.append(r)
        sweep_df = engineer_features(pd.DataFrame(rows))
        return model.predict(sweep_df[feature_cols])

    pred_inc_scm = _predict_sweep_inc(base_scm)
    pred_inc_sc = _predict_sweep_inc(base_sc)

    # Plot side by side
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    axes[0].plot(tt_grid, pred_tt_scm, color="#d62728", linewidth=2.2, label="Cr-Mo (SCM-type, median heat)")
    axes[0].fill_between(tt_grid, pred_tt_scm - q_hat_90, pred_tt_scm + q_hat_90, color="#d62728", alpha=0.12)
    axes[0].plot(tt_grid, pred_tt_sc, color="#1f77b4", linewidth=2.2, label="Plain Carbon (S-C, median heat)")
    axes[0].fill_between(tt_grid, pred_tt_sc - q_hat_90, pred_tt_sc + q_hat_90, color="#1f77b4", alpha=0.12)
    axes[0].axvspan(550, 680, color="#e9ecef", alpha=0.55, label="Dense Q&T training range (550–680 °C)")
    axes[0].set_xlabel("Tempering Temperature TT (°C)  [Tt = 60 min fixed]")
    axes[0].set_ylabel("Predicted Fatigue Strength (MPa)")
    axes[0].set_title("Sensitivity to Tempering Temperature\n(with ±90% Conformal Band)", fontweight="bold")
    axes[0].legend(fontsize=8)

    axes[1].plot(inc_grid, pred_inc_scm, color="#d62728", linewidth=2.2, label="Cr-Mo (SCM-type, TT=600 °C)")
    axes[1].fill_between(inc_grid, pred_inc_scm - q_hat_90, pred_inc_scm + q_hat_90, color="#d62728", alpha=0.12)
    axes[1].plot(inc_grid, pred_inc_sc, color="#1f77b4", linewidth=2.2, label="Plain Carbon (S-C, TT=600 °C)")
    axes[1].fill_between(inc_grid, pred_inc_sc - q_hat_90, pred_inc_sc + q_hat_90, color="#1f77b4", alpha=0.12)
    axes[1].set_xlabel("Total Inclusion Area % (dA + dB + dC)")
    axes[1].set_ylabel("Predicted Fatigue Strength (MPa)")
    axes[1].set_title("Sensitivity to Non-Metallic Inclusions\n(with ±90% Conformal Band)", fontweight="bold")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sensitivity_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # Quantitative summaries in the dense 550-650 C range
    mask_550_650 = (tt_grid >= 550) & (tt_grid <= 650)
    tt_550 = float(np.interp(550, tt_grid, pred_tt_scm))
    tt_650 = float(np.interp(650, tt_grid, pred_tt_scm))
    tt_550_sc = float(np.interp(550, tt_grid, pred_tt_sc))
    tt_650_sc = float(np.interp(650, tt_grid, pred_tt_sc))

    inc_0 = float(pred_inc_scm[0])
    inc_max = float(pred_inc_scm[-1])
    inc_0_sc = float(pred_inc_sc[0])
    inc_max_sc = float(pred_inc_sc[-1])

    return {
        "scm_reference_comp": {k: round(float(v), 4) for k, v in scm_med.items()},
        "sc_reference_comp": {k: round(float(v), 4) for k, v in sc_med.items()},
        "tt_sweep_scm_550_to_650_MPa": [round(tt_550, 2), round(tt_650, 2)],
        "tt_sweep_scm_delta_MPa": round(tt_650 - tt_550, 2),
        "tt_sweep_scm_slope_MPa_per_100C": round(tt_650 - tt_550, 2),
        "tt_sweep_sc_550_to_650_MPa": [round(tt_550_sc, 2), round(tt_650_sc, 2)],
        "tt_sweep_sc_delta_MPa": round(tt_650_sc - tt_550_sc, 2),
        "inc_sweep_scm_0_to_016_MPa": [round(inc_0, 2), round(inc_max, 2)],
        "inc_sweep_scm_delta_MPa": round(inc_max - inc_0, 2),
        "inc_sweep_sc_0_to_016_MPa": [round(inc_0_sc, 2), round(inc_max_sc, 2)],
        "inc_sweep_sc_delta_MPa": round(inc_max_sc - inc_0_sc, 2),
    }


def compute_oof_permutation_importance(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    n_repeats: int = 8,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute permutation importance on held-out GroupKFold test folds (RMSE delta)."""
    all_imp = []
    for i, (tr, te) in enumerate(splits):
        m = clone(estimator)
        m.fit(X.iloc[tr], y[tr])
        pi = permutation_importance(
            m,
            X.iloc[te],
            y[te],
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=random_state + i,
            n_jobs=1,
        )
        all_imp.append(pi.importances_mean)
    arr = np.vstack(all_imp)
    df_imp = (
        pd.DataFrame(
            {
                "feature": X.columns,
                "importance_mean": arr.mean(axis=0),
                "importance_std": arr.std(axis=0, ddof=1),
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    return df_imp


def main() -> None:
    ensure_dirs()
    print("=" * 72)
    print("Steel Fatigue Strength Prediction — Reproducible ML Pipeline")
    print("=" * 72)

    # 1. Load & prepare dataset
    df, y, groups = prepare_dataset(DATA_PATH)
    df[GROUP_COL] = groups
    df["process_family"] = infer_process_family(df)
    df["steel_family"] = infer_steel_grade_family(df)
    group_sizes = df.groupby(GROUP_COL).size()
    df["group_size"] = df[GROUP_COL].map(group_sizes)

    n_rows = len(df)
    n_groups = int(groups.nunique())
    n_carburized = int(df["is_carburized"].sum())
    print(f"Loaded {n_rows} rows, {len(RAW_FEATURE_COLS)} raw features, {len(ENGINEERED_FEATURE_COLS)} engineered features.")
    print(f"Unique composition groups: {n_groups} (sizes: {group_sizes.value_counts().sort_index().to_dict()})")
    print(f"Carburized rows: {n_carburized}, Normalized-only: {(df['process_family']=='Normalized-only').sum()}")
    print(f"Fatigue range: {y.min():.0f} – {y.max():.0f} MPa (mean {y.mean():.1f}, std {y.std(ddof=1):.1f})")

    # EDA plots
    print("\n[Step 1] Generating EDA figures...")
    plot_eda(df)

    # Define honest repeated splits
    group_splits_5x5 = make_repeated_group_splits(groups, n_splits=5, n_repeats=5, random_state=RANDOM_SEED)
    random_splits_5x5 = make_repeated_random_splits(n_rows, n_splits=5, n_repeats=5, random_state=RANDOM_SEED)

    # 2. Feature ablation: Raw vs Raw + Engineered (plus individual additions)
    print("\n[Step 2] Running metallurgy feature ablation (5×5 repeated GroupKFold)...")
    ablation_models = ["Ridge", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"]
    ablation_rows = []
    base_models = get_base_models(RANDOM_SEED)
    for m_name in ablation_models:
        est = base_models[m_name]
        res_raw = evaluate_model_cv(est, df[RAW_FEATURE_COLS], y, group_splits_5x5)
        res_all = evaluate_model_cv(est, df[ALL_FEATURE_COLS], y, group_splits_5x5)
        sr, sa = res_raw["summary"], res_all["summary"]
        ablation_rows.append(
            {
                "Model": m_name,
                "Raw_R2_mean": sr["R2_mean"],
                "Raw_R2_std": sr["R2_std"],
                "Raw_MAE_mean": sr["MAE_mean"],
                "Raw_RMSE_mean": sr["RMSE_mean"],
                "Eng_R2_mean": sa["R2_mean"],
                "Eng_R2_std": sa["R2_std"],
                "Eng_MAE_mean": sa["MAE_mean"],
                "Eng_RMSE_mean": sa["RMSE_mean"],
                "Delta_R2": sa["R2_mean"] - sr["R2_mean"],
                "Delta_MAE_MPa": sa["MAE_mean"] - sr["MAE_mean"],
                "Delta_RMSE_MPa": sa["RMSE_mean"] - sr["RMSE_mean"],
            }
        )
    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(MODELS_DIR / "feature_ablation.csv", index=False)
    print(df_ablation[["Model", "Raw_R2_mean", "Eng_R2_mean", "Delta_R2", "Raw_MAE_mean", "Eng_MAE_mean", "Delta_MAE_MPa"]].to_string(index=False))

    # Single-feature ablation on Ridge & Gradient Boosting & XGBoost
    single_ablation_rows = []
    for m_name in ["Ridge", "Gradient Boosting", "XGBoost"]:
        est = base_models[m_name]
        base_r = evaluate_model_cv(est, df[RAW_FEATURE_COLS], y, group_splits_5x5)["summary"]
        for feat in ENGINEERED_FEATURE_COLS:
            cur_cols = RAW_FEATURE_COLS + [feat]
            r = evaluate_model_cv(est, df[cur_cols], y, group_splits_5x5)["summary"]
            single_ablation_rows.append(
                {
                    "Model": m_name,
                    "Feature_Set": f"Raw + {feat}",
                    "R2_mean": r["R2_mean"],
                    "MAE_mean": r["MAE_mean"],
                    "RMSE_mean": r["RMSE_mean"],
                    "Delta_R2_vs_Raw": r["R2_mean"] - base_r["R2_mean"],
                    "Delta_RMSE_vs_Raw": r["RMSE_mean"] - base_r["RMSE_mean"],
                }
            )
    df_single_ablation = pd.DataFrame(single_ablation_rows)
    df_single_ablation.to_csv(MODELS_DIR / "single_feature_ablation.csv", index=False)

    # 3. Model comparison + Random KFold vs GroupKFold leakage demonstration
    print("\n[Step 3] Running model comparison & leakage demonstration (5×5 CV)...")
    comp_rows = []
    X_all = df[ALL_FEATURE_COLS]
    for m_name, est in base_models.items():
        res_g = evaluate_model_cv(est, X_all, y, group_splits_5x5)
        res_r = evaluate_model_cv(est, X_all, y, random_splits_5x5)
        sg, sr = res_g["summary"], res_r["summary"]
        comp_rows.append(
            {
                "Model": m_name,
                "Group_R2_mean": sg["R2_mean"],
                "Group_R2_std": sg["R2_std"],
                "Group_MAE_mean": sg["MAE_mean"],
                "Group_MAE_std": sg["MAE_std"],
                "Group_RMSE_mean": sg["RMSE_mean"],
                "Group_RMSE_std": sg["RMSE_std"],
                "Group_MAPE_mean": sg["MAPE_mean"],
                "Group_MAPE_std": sg["MAPE_std"],
                "Random_R2_mean": sr["R2_mean"],
                "Random_R2_std": sr["R2_std"],
                "Random_MAE_mean": sr["MAE_mean"],
                "Random_MAE_std": sr["MAE_std"],
                "Random_RMSE_mean": sr["RMSE_mean"],
                "Random_RMSE_std": sr["RMSE_std"],
                "Random_MAPE_mean": sr["MAPE_mean"],
                "Random_MAPE_std": sr["MAPE_std"],
                "Leakage_Delta_R2": sr["R2_mean"] - sg["R2_mean"],
                "Leakage_Delta_MAE": sr["MAE_mean"] - sg["MAE_mean"],
                "Leakage_Delta_RMSE": sr["RMSE_mean"] - sg["RMSE_mean"],
            }
        )
    df_comp = pd.DataFrame(comp_rows).sort_values("Group_R2_mean", ascending=False).reset_index(drop=True)
    df_comp.to_csv(MODELS_DIR / "model_comparison.csv", index=False)
    plot_leakage_comparison(df_comp)
    print(
        df_comp[
            ["Model", "Group_R2_mean", "Group_MAE_mean", "Group_RMSE_mean", "Random_R2_mean", "Random_MAE_mean", "Leakage_Delta_R2"]
        ].to_string(index=False)
    )

    # 4. Nested GroupKFold hyperparameter tuning (zero test-fold leakage!)
    print("\n[Step 4] Running Nested GroupKFold tuning (2×5 = 10 outer folds, 3 inner folds, 12 candidates)...")
    outer_nested_splits = make_repeated_group_splits(groups, n_splits=5, n_repeats=2, random_state=RANDOM_SEED)
    tuning_specs = get_tuning_specs(RANDOM_SEED)
    nested_results: Dict[str, Dict[str, Any]] = {}
    nested_rows = []
    for m_name, (base_est, param_dist) in tuning_specs.items():
        print(f"  -> Tuning {m_name}...", flush=True)
        builder = make_tuned_builder(base_est, param_dist, n_iter=12, inner_splits=3)
        res = evaluate_nested_group_cv(builder, X_all, y, groups, outer_nested_splits, random_state=RANDOM_SEED)
        nested_results[m_name] = res
        s = res["summary"]
        nested_rows.append(
            {
                "Model": m_name,
                "Nested_R2_mean": s["R2_mean"],
                "Nested_R2_std": s["R2_std"],
                "Nested_MAE_mean": s["MAE_mean"],
                "Nested_MAE_std": s["MAE_std"],
                "Nested_RMSE_mean": s["RMSE_mean"],
                "Nested_RMSE_std": s["RMSE_std"],
                "Nested_MAPE_mean": s["MAPE_mean"],
                "Nested_MAPE_std": s["MAPE_std"],
            }
        )
    df_nested = pd.DataFrame(nested_rows).sort_values("Nested_R2_mean", ascending=False).reset_index(drop=True)
    df_nested.to_csv(MODELS_DIR / "nested_cv_results.csv", index=False)
    print("\nNested GroupKFold Tuned Results:")
    print(df_nested.to_string(index=False))

    # Pick winner among tree models? Pick overall best R2; note if tree model wins directly
    best_model_name = str(df_nested.iloc[0]["Model"])
    best_nested = nested_results[best_model_name]
    best_s = best_nested["summary"]
    oof_pred = best_nested["oof_mean_pred"]
    print(f"\nBest tuned model (Nested GroupKFold R²): {best_model_name}")
    print(
        f"  R² = {best_s['R2_mean']:.4f} ± {best_s['R2_std']:.4f} | "
        f"MAE = {best_s['MAE_mean']:.2f} ± {best_s['MAE_std']:.2f} MPa | "
        f"RMSE = {best_s['RMSE_mean']:.2f} ± {best_s['RMSE_std']:.2f} MPa | "
        f"MAPE = {best_s['MAPE_mean']:.2f} ± {best_s['MAPE_std']:.2f}%"
    )

    # Also check raw-vs-engineered for best model tuned params? We'll tune final model on ALL_FEATURE_COLS.
    print("\n[Step 4b] Selecting final hyperparameters via GroupKFold on full training set...")
    best_base_est, best_param_dist = tuning_specs[best_model_name]
    final_builder = make_tuned_builder(best_base_est, best_param_dist, n_iter=40, inner_splits=5)
    final_model, final_params = final_builder(X_all, y.values, groups.values, RANDOM_SEED)
    print(f"  Final tuned params for {best_model_name}: {final_params}")

    # Evaluate final selected config consistently across 5x5 GroupKFold and 5x5 Random KFold
    final_group_5x5 = evaluate_model_cv(final_model, X_all, y, group_splits_5x5, collect_oof=True)
    final_random_5x5 = evaluate_model_cv(final_model, X_all, y, random_splits_5x5, collect_oof=False)

    # Diagnostic plot & slice error analysis using honest nested OOF predictions
    plot_predicted_vs_actual_residuals(
        df,
        y.values,
        oof_pred,
        best_model_name,
        best_s["R2_mean"],
        best_s["MAE_mean"],
        best_s["RMSE_mean"],
    )

    err_by_process = compute_slice_error_table(df, y.values, oof_pred, "process_family")
    err_by_steel = compute_slice_error_table(df, y.values, oof_pred, "steel_family")
    err_by_gsize = compute_slice_error_table(df, y.values, oof_pred, "group_size")
    err_by_process.to_csv(MODELS_DIR / "error_by_process.csv", index=False)
    err_by_steel.to_csv(MODELS_DIR / "error_by_steel_family.csv", index=False)
    err_by_gsize.to_csv(MODELS_DIR / "error_by_group_size.csv", index=False)

    worst_df = df[
        ["process_family", "steel_family", "group_size", "C", "Si", "Mn", "Cr", "Ni", "Mo", "TT", "CT", "total_inclusions", TARGET_COL]
    ].copy()
    worst_df["Predicted_MPa"] = oof_pred
    worst_df["Residual_MPa"] = y.values - oof_pred
    worst_df["AbsError_MPa"] = np.abs(worst_df["Residual_MPa"])
    worst_top10 = worst_df.sort_values("AbsError_MPa", ascending=False).head(10).reset_index(drop=True)
    worst_top10.to_csv(MODELS_DIR / "worst_errors.csv", index=False)
    print("\nError by Process Family (Nested GroupKFold OOF):")
    print(err_by_process.to_string(index=False))

    # 5. Metallurgical Interpretation: Permutation Importance + SHAP
    print("\n[Step 5] Computing out-of-fold permutation importance and SHAP explanations...")
    perm_df = compute_oof_permutation_importance(final_model, X_all, y.values, outer_nested_splits, n_repeats=10)
    perm_df.to_csv(MODELS_DIR / "permutation_importance.csv", index=False)
    plot_permutation_importance(perm_df, best_model_name, top_k=15)

    # For SHAP TreeExplainer, use best tree model (if best_model_name is tree-based, use final_model directly)
    tree_names = {"Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"}
    if best_model_name in tree_names:
        shap_model = final_model
        shap_model_name = best_model_name
    else:
        best_tree_row = df_nested[df_nested["Model"].isin(tree_names)].iloc[0]
        shap_model_name = str(best_tree_row["Model"])
        t_est, t_dist = tuning_specs[shap_model_name]
        shap_model, _ = make_tuned_builder(t_est, t_dist, n_iter=30, inner_splits=5)(X_all, y.values, groups.values, RANDOM_SEED)
        print(f"  (Using best tree model {shap_model_name} for exact TreeSHAP explanations.)")

    shap_values, expected_value, shap_imp = plot_shap_analysis(shap_model, X_all, shap_model_name)
    shap_imp.to_csv(MODELS_DIR / "shap_importance.csv", index=False)
    print("Top 10 features by Permutation Importance (ΔRMSE, MPa):")
    print(perm_df.head(10).to_string(index=False))
    print("\nTop 10 features by Mean |SHAP| (MPa):")
    print(shap_imp.head(10).to_string(index=False))

    # 6. Uncertainty quantification & sensitivity analysis
    print("\n[Step 6] Evaluating 90% prediction intervals (Conformal vs Quantile GBR)...")
    conf_res = evaluate_conformal_intervals_grouped(
        final_model,
        X_all,
        y,
        groups,
        outer_nested_splits,
        alpha=0.10,
        inner_splits=5,
    )
    qgbr_res = evaluate_quantile_gbr_intervals(X_all, y, outer_nested_splits, alpha=0.10)
    print(
        f"  Conformal (OOF GroupKFold, nominal 90%): coverage = {conf_res['empirical_coverage_mean']*100:.1f}% "
        f"± {conf_res['empirical_coverage_std']*100:.1f}%, width = {conf_res['mean_width_mpa']:.1f} MPa, "
        f"q_hat = ±{conf_res['q_hat_mean_mpa']:.1f} MPa"
    )
    print(
        f"  Quantile GBR (nominal 90%):              coverage = {qgbr_res['empirical_coverage_mean']*100:.1f}% "
        f"± {qgbr_res['empirical_coverage_std']*100:.1f}%, width = {qgbr_res['mean_width_mpa']:.1f} MPa"
    )

    plot_uncertainty_intervals(
        y.values,
        conf_res["oof_pred"],
        conf_res["oof_lo"],
        conf_res["oof_hi"],
        conf_res["empirical_coverage_mean"],
        conf_res["mean_width_mpa"],
        f"CV Conformal Prediction — {best_model_name}",
    )

    # Final conformal q_hat computed on full dataset via 5-fold GroupKFold OOF residuals
    gkf_full = GroupKFold(n_splits=5)
    oof_abs_res_full = np.zeros(n_rows, dtype=float)
    for tr, va in gkf_full.split(X_all, y.values, groups.values):
        m_tmp = clone(final_model)
        m_tmp.fit(X_all.iloc[tr], y.values[tr])
        oof_abs_res_full[va] = np.abs(y.values[va] - m_tmp.predict(X_all.iloc[va]))
    q_level_full = min(np.ceil(0.90 * (n_rows + 1)) / n_rows, 1.0)
    q_hat_90_final = float(np.quantile(oof_abs_res_full, q_level_full))
    print(f"  Saved final 90% conformal half-width q_hat_90 = ±{q_hat_90_final:.2f} MPa")

    print("\n[Step 6b] Running sensitivity sweeps (TT and inclusions)...")
    sens_summary = run_sensitivity_analysis(final_model, df, ALL_FEATURE_COLS, q_hat_90_final)
    print(f"  Cr-Mo TT 550->650°C: {sens_summary['tt_sweep_scm_550_to_650_MPa']} MPa (Δ = {sens_summary['tt_sweep_scm_delta_MPa']:+.1f} MPa)")
    print(f"  Plain C TT 550->650°C: {sens_summary['tt_sweep_sc_550_to_650_MPa']} MPa (Δ = {sens_summary['tt_sweep_sc_delta_MPa']:+.1f} MPa)")
    print(f"  Cr-Mo inclusions 0->0.16%: {sens_summary['inc_sweep_scm_0_to_016_MPa']} MPa (Δ = {sens_summary['inc_sweep_scm_delta_MPa']:+.1f} MPa)")
    print(f"  Plain C inclusions 0->0.16%: {sens_summary['inc_sweep_sc_0_to_016_MPa']} MPa (Δ = {sens_summary['inc_sweep_sc_delta_MPa']:+.1f} MPa)")

    # Save final artifacts for Streamlit app & reproducibility
    raw_ranges = compute_feature_ranges(df, RAW_FEATURE_COLS)
    all_ranges = compute_feature_ranges(df, ALL_FEATURE_COLS)

    # Also compute quantitative correlation facts for honest metallurgical check
    met_checks = {
        "spearman_C_vs_Fatigue_all": float(df["C"].corr(y, method="spearman")),
        "spearman_C_vs_Fatigue_non_carburized": float(df.loc[df["is_carburized"] == 0, "C"].corr(df.loc[df["is_carburized"] == 0, TARGET_COL], method="spearman")),
        "spearman_TT_vs_Fatigue_QT": float(df.loc[(df["is_carburized"] == 0) & (df["Tt"] > 0), "TT"].corr(df.loc[(df["is_carburized"] == 0) & (df["Tt"] > 0), TARGET_COL], method="spearman")),
        "spearman_HJP_vs_Fatigue_QT": float(df.loc[(df["is_carburized"] == 0) & (df["Tt"] > 0), "HJP"].corr(df.loc[(df["is_carburized"] == 0) & (df["Tt"] > 0), TARGET_COL], method="spearman")),
        "spearman_Cr_vs_Fatigue_all": float(df["Cr"].corr(y, method="spearman")),
        "spearman_Mo_vs_Fatigue_all": float(df["Mo"].corr(y, method="spearman")),
        "spearman_inclusions_vs_Fatigue_all": float(df["total_inclusions"].corr(y, method="spearman")),
        "spearman_inclusions_vs_Fatigue_non_carb": float(df.loc[df["is_carburized"] == 0, "total_inclusions"].corr(df.loc[df["is_carburized"] == 0, TARGET_COL], method="spearman")),
        "spearman_inclusions_vs_Cr": float(df["total_inclusions"].corr(df["Cr"], method="spearman")),
        "spearman_inclusions_vs_Mo": float(df["total_inclusions"].corr(df["Mo"], method="spearman")),
    }

    bundle = {
        "model": final_model,
        "model_name": best_model_name,
        "final_params": final_params,
        "shap_model": shap_model,
        "shap_model_name": shap_model_name,
        "shap_expected_value": expected_value,
        "feature_cols": ALL_FEATURE_COLS,
        "raw_feature_cols": RAW_FEATURE_COLS,
        "engineered_feature_cols": ENGINEERED_FEATURE_COLS,
        "raw_ranges": raw_ranges,
        "all_ranges": all_ranges,
        "q_hat_90": q_hat_90_final,
        "nominal_coverage": 0.90,
        "random_seed": RANDOM_SEED,
        "dataset_rows": n_rows,
        "n_groups": n_groups,
    }
    joblib.dump(bundle, MODELS_DIR / "final_model.joblib")

    summary_json = {
        "dataset": {
            "n_rows": n_rows,
            "n_raw_features": len(RAW_FEATURE_COLS),
            "n_engineered_features": len(ENGINEERED_FEATURE_COLS),
            "n_groups": n_groups,
            "group_size_counts": {str(k): int(v) for k, v in group_sizes.value_counts().sort_index().items()},
            "n_carburized": n_carburized,
            "process_family_counts": {str(k): int(v) for k, v in df["process_family"].value_counts().items()},
            "fatigue_min": float(y.min()),
            "fatigue_max": float(y.max()),
            "fatigue_mean": float(y.mean()),
            "fatigue_std": float(y.std(ddof=1)),
        },
        "best_model_name": best_model_name,
        "best_model_params": {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v) for k, v in final_params.items()},
        "best_model_nested_group_cv": {k: round(v, 4) for k, v in best_s.items()},
        "best_model_fixed_5x5_group_cv": {k: round(v, 4) for k, v in final_group_5x5["summary"].items()},
        "best_model_fixed_5x5_random_cv": {k: round(v, 4) for k, v in final_random_5x5["summary"].items()},
        "uncertainty": {
            "conformal_90": {
                "coverage_mean": round(conf_res["empirical_coverage_mean"], 4),
                "coverage_std": round(conf_res["empirical_coverage_std"], 4),
                "mean_width_mpa": round(conf_res["mean_width_mpa"], 2),
                "q_hat_cv_mean_mpa": round(conf_res["q_hat_mean_mpa"], 2),
                "q_hat_final_mpa": round(q_hat_90_final, 2),
            },
            "quantile_gbr_90": {
                "coverage_mean": round(qgbr_res["empirical_coverage_mean"], 4),
                "coverage_std": round(qgbr_res["empirical_coverage_std"], 4),
                "mean_width_mpa": round(qgbr_res["mean_width_mpa"], 2),
            },
        },
        "sensitivity": sens_summary,
        "metallurgical_correlations": {k: round(v, 4) for k, v in met_checks.items()},
        "top_5_permutation_features": perm_df.head(5).to_dict(orient="records"),
        "top_5_shap_features": shap_imp.head(5).to_dict(orient="records"),
        "shap_model_name": shap_model_name,
    }
    with open(MODELS_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 72)
    print(f"DONE! Saved model bundle to {MODELS_DIR / 'final_model.joblib'}")
    print(f"Saved metrics & summary to {MODELS_DIR / 'results_summary.json'}")
    print(f"Saved figures to {FIGURES_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
