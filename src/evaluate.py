"""Cross-validation, metrics, leakage diagnostics, and uncertainty evaluation."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold

from src.features import RANDOM_SEED


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics: R2, MAE (MPa), RMSE (MPa), and MAPE (%)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    nonzero = y_true_arr != 0
    mape = float(np.mean(np.abs((y_true_arr[nonzero] - y_pred_arr[nonzero]) / y_true_arr[nonzero])) * 100.0)
    return {"R2": r2, "MAE": mae, "RMSE": rmse, "MAPE": mape}


def make_repeated_group_splits(
    groups: pd.Series | np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = RANDOM_SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate deterministic repeated GroupKFold splits by shuffling unique group IDs.

    Shuffling at the group level guarantees that:
      1. Every composition group stays wholly in train OR wholly in test (zero heat leakage).
      2. Each repeat creates a fresh partition of the 155 steel heats across the 5 folds.
    """
    groups_arr = np.asarray(groups)
    unique_groups = np.unique(groups_arr)
    rng = np.random.default_rng(random_state)

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_repeats):
        shuffled_groups = rng.permutation(unique_groups)
        group_kf = KFold(n_splits=n_splits, shuffle=False)
        for train_g_idx, test_g_idx in group_kf.split(shuffled_groups):
            train_groups = shuffled_groups[train_g_idx]
            test_groups = shuffled_groups[test_g_idx]
            train_idx = np.where(np.isin(groups_arr, train_groups))[0]
            test_idx = np.where(np.isin(groups_arr, test_groups))[0]
            splits.append((train_idx, test_idx))
    return splits


def make_repeated_random_splits(
    n_samples: int,
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = RANDOM_SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate plain repeated random KFold splits (for leakage comparison only)."""
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    return list(rkf.split(np.arange(n_samples)))


def evaluate_model_cv(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    collect_oof: bool = False,
) -> Dict[str, Any]:
    """Evaluate a scikit-learn compatible estimator across precomputed CV splits.

    Returns fold-level metrics, mean/std summary, and optionally averaged OOF
    predictions across repeats (one mean prediction per sample).
    """
    y_arr = np.asarray(y, dtype=float)
    fold_metrics: List[Dict[str, float]] = []

    oof_sum = np.zeros(len(y_arr), dtype=float)
    oof_count = np.zeros(len(y_arr), dtype=int)
    all_y_true: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []

    for train_idx, test_idx in splits:
        model = clone(estimator)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        fold_metrics.append(compute_metrics(y_test, preds))

        if collect_oof:
            oof_sum[test_idx] += preds
            oof_count[test_idx] += 1
            all_y_true.append(y_test)
            all_y_pred.append(preds)

    mdf = pd.DataFrame(fold_metrics)
    summary: Dict[str, float] = {}
    for col in ["R2", "MAE", "RMSE", "MAPE"]:
        summary[f"{col}_mean"] = float(mdf[col].mean())
        summary[f"{col}_std"] = float(mdf[col].std(ddof=1))

    result: Dict[str, Any] = {
        "summary": summary,
        "fold_metrics": mdf,
    }
    if collect_oof:
        result["oof_mean_pred"] = oof_sum / np.maximum(oof_count, 1)
        result["all_y_true"] = np.concatenate(all_y_true)
        result["all_y_pred"] = np.concatenate(all_y_pred)
    return result


def evaluate_nested_group_cv(
    builder_fn: Callable[[pd.DataFrame, np.ndarray, np.ndarray, int], Tuple[Any, Dict[str, Any]]],
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Run honest nested GroupKFold CV: tuning happens strictly inside each train fold.

    `builder_fn(X_train, y_train, groups_train, seed)` returns `(fitted_best_model, best_params)`.
    """
    y_arr = np.asarray(y, dtype=float)
    groups_arr = np.asarray(groups)
    fold_metrics: List[Dict[str, float]] = []
    chosen_params: List[Dict[str, Any]] = []

    oof_sum = np.zeros(len(y_arr), dtype=float)
    oof_count = np.zeros(len(y_arr), dtype=int)
    oof_residuals_all: List[np.ndarray] = []

    for i, (train_idx, test_idx) in enumerate(outer_splits):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_arr[train_idx], y_arr[test_idx]
        g_train = groups_arr[train_idx]

        model, params = builder_fn(X_train, y_train, g_train, random_state + i)
        preds = model.predict(X_test)

        fold_metrics.append(compute_metrics(y_test, preds))
        chosen_params.append(params)

        oof_sum[test_idx] += preds
        oof_count[test_idx] += 1
        oof_residuals_all.append(y_test - preds)

    mdf = pd.DataFrame(fold_metrics)
    summary: Dict[str, float] = {}
    for col in ["R2", "MAE", "RMSE", "MAPE"]:
        summary[f"{col}_mean"] = float(mdf[col].mean())
        summary[f"{col}_std"] = float(mdf[col].std(ddof=1))

    return {
        "summary": summary,
        "fold_metrics": mdf,
        "chosen_params": chosen_params,
        "oof_mean_pred": oof_sum / np.maximum(oof_count, 1),
        "oof_residuals_all": np.concatenate(oof_residuals_all),
    }


def evaluate_conformal_intervals(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 0.10,
) -> Dict[str, Any]:
    """Evaluate honest split-conformal prediction intervals under GroupKFold.

    For each outer fold:
      - We run an inner calibration split (using inner GroupKFold on train_idx) to
        compute nonconformity scores |y_cal - y_hat_cal| WITHOUT peeking at test_idx.
      - The finite-sample conformal quantile q_hat gives [y_hat - q_hat, y_hat + q_hat].
      - We record empirical test coverage and mean interval width in MPa.
    """
    y_arr = np.asarray(y, dtype=float)
    coverages: List[float] = []
    widths: List[float] = []
    fold_qhats: List[float] = []

    oof_lo_sum = np.zeros(len(y_arr), dtype=float)
    oof_hi_sum = np.zeros(len(y_arr), dtype=float)
    oof_count = np.zeros(len(y_arr), dtype=int)

    # Note: we do a 5-fold inner OOF calibration inside each outer train split
    # using standard GroupKFold on a synthetic hash-shuffled order? Calling with
    # contiguous train indices is fine if we pass exact group array via closure.
    raise NotImplementedError("Use evaluate_conformal_intervals_grouped with groups argument.")


def evaluate_conformal_intervals_grouped(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 0.10,
    inner_splits: int = 5,
) -> Dict[str, Any]:
    """Evaluate CV+ / OOF-conformal 90% prediction intervals under GroupKFold."""
    y_arr = np.asarray(y, dtype=float)
    groups_arr = np.asarray(groups)

    coverages: List[float] = []
    widths: List[float] = []
    q_hats: List[float] = []
    all_y_true: List[np.ndarray] = []
    all_lo: List[np.ndarray] = []
    all_hi: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []

    oof_pred_sum = np.zeros(len(y_arr), dtype=float)
    oof_lo_sum = np.zeros(len(y_arr), dtype=float)
    oof_hi_sum = np.zeros(len(y_arr), dtype=float)
    oof_count = np.zeros(len(y_arr), dtype=int)

    for train_idx, test_idx in splits:
        X_tr, y_tr, g_tr = X.iloc[train_idx], y_arr[train_idx], groups_arr[train_idx]
        X_te, y_te = X.iloc[test_idx], y_arr[test_idx]

        # Inner GroupKFold OOF absolute residuals strictly inside outer train fold
        inner_gkf = GroupKFold(n_splits=inner_splits)
        abs_res = np.zeros(len(train_idx), dtype=float)
        for itr, iva in inner_gkf.split(X_tr, y_tr, g_tr):
            m_in = clone(estimator)
            m_in.fit(X_tr.iloc[itr], y_tr[itr])
            abs_res[iva] = np.abs(y_tr[iva] - m_in.predict(X_tr.iloc[iva]))

        n_cal = len(abs_res)
        q_level = min(np.ceil((1.0 - alpha) * (n_cal + 1)) / n_cal, 1.0)
        q_hat = float(np.quantile(abs_res, q_level))
        q_hats.append(q_hat)

        m_full = clone(estimator)
        m_full.fit(X_tr, y_tr)
        pred = m_full.predict(X_te)
        lo = pred - q_hat
        hi = pred + q_hat

        cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
        coverages.append(cov)
        widths.append(float(np.mean(hi - lo)))

        oof_pred_sum[test_idx] += pred
        oof_lo_sum[test_idx] += lo
        oof_hi_sum[test_idx] += hi
        oof_count[test_idx] += 1

        all_y_true.append(y_te)
        all_lo.append(lo)
        all_hi.append(hi)
        all_pred.append(pred)

    return {
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage_mean": float(np.mean(coverages)),
        "empirical_coverage_std": float(np.std(coverages, ddof=1)),
        "mean_width_mpa": float(np.mean(widths)),
        "q_hat_mean_mpa": float(np.mean(q_hats)),
        "oof_pred": oof_pred_sum / np.maximum(oof_count, 1),
        "oof_lo": oof_lo_sum / np.maximum(oof_count, 1),
        "oof_hi": oof_hi_sum / np.maximum(oof_count, 1),
    }


def evaluate_quantile_gbr_intervals(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 0.10,
    gbr_params: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Evaluate Quantile Gradient Boosting [alpha/2, 1-alpha/2] prediction intervals."""
    from sklearn.ensemble import GradientBoostingRegressor

    y_arr = np.asarray(y, dtype=float)
    base_params = dict(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        subsample=0.85,
        random_state=RANDOM_SEED,
    )
    if gbr_params:
        base_params.update(gbr_params)

    coverages: List[float] = []
    widths: List[float] = []

    oof_lo_sum = np.zeros(len(y_arr), dtype=float)
    oof_hi_sum = np.zeros(len(y_arr), dtype=float)
    oof_med_sum = np.zeros(len(y_arr), dtype=float)
    oof_count = np.zeros(len(y_arr), dtype=int)

    for train_idx, test_idx in splits:
        X_tr, y_tr = X.iloc[train_idx], y_arr[train_idx]
        X_te, y_te = X.iloc[test_idx], y_arr[test_idx]

        m_lo = GradientBoostingRegressor(loss="quantile", alpha=alpha / 2.0, **base_params)
        m_hi = GradientBoostingRegressor(loss="quantile", alpha=1.0 - alpha / 2.0, **base_params)
        m_med = GradientBoostingRegressor(loss="quantile", alpha=0.50, **base_params)

        m_lo.fit(X_tr, y_tr)
        m_hi.fit(X_tr, y_tr)
        m_med.fit(X_tr, y_tr)

        lo = m_lo.predict(X_te)
        hi = m_hi.predict(X_te)
        med = m_med.predict(X_te)

        # Guard against minor quantile crossing
        lo_fixed = np.minimum(lo, hi)
        hi_fixed = np.maximum(lo, hi)

        coverages.append(float(np.mean((y_te >= lo_fixed) & (y_te <= hi_fixed))))
        widths.append(float(np.mean(hi_fixed - lo_fixed)))

        oof_lo_sum[test_idx] += lo_fixed
        oof_hi_sum[test_idx] += hi_fixed
        oof_med_sum[test_idx] += med
        oof_count[test_idx] += 1

    return {
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage_mean": float(np.mean(coverages)),
        "empirical_coverage_std": float(np.std(coverages, ddof=1)),
        "mean_width_mpa": float(np.mean(widths)),
        "oof_med": oof_med_sum / np.maximum(oof_count, 1),
        "oof_lo": oof_lo_sum / np.maximum(oof_count, 1),
        "oof_hi": oof_hi_sum / np.maximum(oof_count, 1),
    }


def compute_slice_error_table(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    slice_col: str,
) -> pd.DataFrame:
    """Compute MAE, RMSE, R2, MAPE, and bias (pred - actual) across slices."""
    rows = []
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    for label, idx in df_meta.groupby(slice_col).groups.items():
        pos = df_meta.index.get_indexer(idx)
        yt = y_true_arr[pos]
        yp = y_pred_arr[pos]
        m = compute_metrics(yt, yp) if len(yt) >= 2 else {"R2": np.nan, "MAE": float(np.abs(yt - yp).mean()), "RMSE": float(np.abs(yt - yp).mean()), "MAPE": float(np.mean(np.abs((yt - yp) / yt)) * 100.0)}
        rows.append(
            {
                slice_col: str(label),
                "n_samples": int(len(yt)),
                "y_mean_MPa": float(np.mean(yt)),
                "MAE_MPa": m["MAE"],
                "RMSE_MPa": m["RMSE"],
                "MAPE_pct": m["MAPE"],
                "R2": m["R2"],
                "Bias_MPa": float(np.mean(yp - yt)),
            }
        )
    return pd.DataFrame(rows).sort_values("MAE_MPa", ascending=False).reset_index(drop=True)
