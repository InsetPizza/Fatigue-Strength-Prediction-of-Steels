"""Interactive Streamlit app for steel fatigue strength prediction & SHAP explanation.

Run from the repository root:
    streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.features import (
    COMP_COLS,
    ENGINEERED_FEATURE_COLS,
    FEATURE_METADATA,
    INCLUSION_COLS,
    PROCESS_COLS,
    check_extrapolation_warnings,
    engineer_features,
)

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"

PRESETS: Dict[str, Dict[str, float]] = {
    "Cr-Mo Q&T (SCM-type)": {
        "NT": 870.0, "THT": 855.0, "THt": 30.0, "THQCr": 8.0,
        "CT": 30.0, "Ct": 0.0, "DT": 30.0, "Dt": 0.0,
        "QmT": 30.0, "TT": 600.0, "Tt": 60.0, "TCr": 24.0,
        "C": 0.40, "Si": 0.25, "Mn": 0.75, "P": 0.015, "S": 0.014,
        "Ni": 0.05, "Cr": 1.02, "Cu": 0.08, "Mo": 0.17,
        "RedRatio": 820.0, "dA": 0.04, "dB": 0.00, "dC": 0.01,
    },
    "Plain Carbon Q&T (S45C-type)": {
        "NT": 845.0, "THT": 845.0, "THt": 30.0, "THQCr": 24.0,
        "CT": 30.0, "Ct": 0.0, "DT": 30.0, "Dt": 0.0,
        "QmT": 30.0, "TT": 600.0, "Tt": 60.0, "TCr": 24.0,
        "C": 0.45, "Si": 0.25, "Mn": 0.75, "P": 0.018, "S": 0.019,
        "Ni": 0.02, "Cr": 0.06, "Cu": 0.02, "Mo": 0.00,
        "RedRatio": 1270.0, "dA": 0.08, "dB": 0.01, "dC": 0.00,
    },
    "Carburized Ni-Cr-Mo": {
        "NT": 930.0, "THT": 30.0, "THt": 0.0, "THQCr": 0.0,
        "CT": 930.0, "Ct": 469.8, "DT": 850.0, "Dt": 15.0,
        "QmT": 60.0, "TT": 160.0, "Tt": 120.0, "TCr": 0.5,
        "C": 0.21, "Si": 0.29, "Mn": 0.62, "P": 0.015, "S": 0.016,
        "Ni": 1.62, "Cr": 0.59, "Cu": 0.07, "Mo": 0.21,
        "RedRatio": 440.0, "dA": 0.01, "dB": 0.00, "dC": 0.00,
    },
    "High-Si Spring Steel": {
        "NT": 845.0, "THT": 845.0, "THt": 30.0, "THQCr": 8.0,
        "CT": 30.0, "Ct": 0.0, "DT": 30.0, "Dt": 0.0,
        "QmT": 30.0, "TT": 430.0, "Tt": 60.0, "TCr": 24.0,
        "C": 0.60, "Si": 1.96, "Mn": 0.85, "P": 0.019, "S": 0.004,
        "Ni": 0.05, "Cr": 0.15, "Cu": 0.12, "Mo": 0.00,
        "RedRatio": 721.0, "dA": 0.02, "dB": 0.00, "dC": 0.02,
    },
}


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. Run `python src/train.py` first."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_shap_explainer(_shap_model):
    return shap.TreeExplainer(_shap_model)


def main() -> None:
    st.set_page_config(
        page_title="Steel Fatigue Strength Predictor",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("Steel Fatigue Strength Predictor & Metallurgical Interpreter")
    st.caption(
        "Trained on the NIMS rotating-bending fatigue dataset (437 lab specimens, 155 unique steel compositions) "
        "with honest composition-grouped validation and conformal uncertainty."
    )

    bundle = load_bundle()
    model = bundle["model"]
    model_name = bundle["model_name"]
    feature_cols = bundle["feature_cols"]
    raw_ranges = bundle["raw_ranges"]
    q_hat_90 = float(bundle["q_hat_90"])
    explainer = load_shap_explainer(bundle["shap_model"])
    expected_value = float(bundle["shap_expected_value"])

    # Sidebar presets
    st.sidebar.header("Steel Preset")
    preset_name = st.sidebar.selectbox("Start from a representative grade", list(PRESETS.keys()))
    defaults = PRESETS[preset_name]
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Model:** `{model_name}`  \n"
        f"**90% Conformal Band:** `±{q_hat_90:.1f} MPa`  \n"
        f"**Training rows:** `{bundle['dataset_rows']}` (`{bundle['n_groups']}` heats)"
    )
    st.sidebar.info(
        "Note: Predictions apply to polished laboratory rotating-bending specimens "
        "within the NIMS training ranges—not directly to unfactored industrial components."
    )

    inputs: Dict[str, float] = {}

    st.subheader("1. Input Parameters")
    tab_comp, tab_proc, tab_inc = st.tabs(
        ["Chemical Composition (wt%)", "Heat Treatment & Rolling", "Non-Metallic Inclusions (area %)"]
    )

    with tab_comp:
        cols = st.columns(3)
        for idx, feat in enumerate(COMP_COLS):
            r = raw_ranges[feat]
            step = 0.001 if feat in ("P", "S") else 0.01
            with cols[idx % 3]:
                inputs[feat] = st.number_input(
                    f"{FEATURE_METADATA[feat]['label']}  [{r['min']:.3g}–{r['max']:.3g}]",
                    value=float(defaults[feat]),
                    step=step,
                    format="%.3f" if feat in ("P", "S") else "%.2f",
                    key=f"{preset_name}_{feat}",
                )

    with tab_proc:
        cols = st.columns(3)
        proc_with_rr = PROCESS_COLS + ["RedRatio"]
        for idx, feat in enumerate(proc_with_rr):
            r = raw_ranges[feat]
            with cols[idx % 3]:
                inputs[feat] = st.number_input(
                    f"{FEATURE_METADATA[feat]['label']}  [{r['min']:.3g}–{r['max']:.3g}]",
                    value=float(defaults[feat]),
                    step=1.0 if feat not in ("TCr", "Ct", "Dt") else 0.5,
                    format="%.1f",
                    key=f"{preset_name}_{feat}",
                )

    with tab_inc:
        cols = st.columns(3)
        for idx, feat in enumerate(INCLUSION_COLS):
            r = raw_ranges[feat]
            with cols[idx % 3]:
                inputs[feat] = st.number_input(
                    f"{FEATURE_METADATA[feat]['label']}  [{r['min']:.3g}–{r['max']:.3g}]",
                    value=float(defaults[feat]),
                    step=0.005,
                    format="%.3f",
                    key=f"{preset_name}_{feat}",
                )

    # Check extrapolation risk
    extrap_warnings = check_extrapolation_warnings(inputs, raw_ranges)
    if extrap_warnings:
        st.warning(
            "**Extrapolation Risk Warning:** One or more inputs lie outside the NIMS training ranges. "
            "Tree ensembles do not extrapolate reliably outside observed chemistry/processing regimes.\n\n"
            + "\n".join(f"- {w}" for w in extrap_warnings)
        )

    # Compute engineered features and predict
    df_in = engineer_features(pd.DataFrame([inputs]))
    X_in = df_in[feature_cols]
    pred = float(model.predict(X_in)[0])
    lo = pred - q_hat_90
    hi = pred + q_hat_90

    st.subheader("2. Prediction & Uncertainty")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Fatigue Strength", f"{pred:.1f} MPa")
    m2.metric("90% Lower Bound", f"{lo:.1f} MPa")
    m3.metric("90% Upper Bound", f"{hi:.1f} MPa")
    m4.metric("Interval Half-Width", f"±{q_hat_90:.1f} MPa")

    with st.expander("Derived Metallurgy-Engineered Features", expanded=True):
        ecols = st.columns(5)
        for col_ui, feat in zip(ecols, ENGINEERED_FEATURE_COLS):
            val = float(df_in[feat].iloc[0])
            fmt = f"{int(val)}" if feat == "is_carburized" else f"{val:,.1f}" if feat == "HJP" else f"{val:.3f}"
            col_ui.metric(feat, fmt)

    # 3. Local SHAP explanation + interactive tempering curve
    st.subheader("3. Explanation & Tempering Sensitivity")
    left, right = st.columns([1.15, 1.0])

    with left:
        st.markdown(f"**Local SHAP Explanation** ({bundle['shap_model_name']}, baseline = {expected_value:.1f} MPa)")
        sv = np.ravel(explainer.shap_values(X_in)[0])
        contrib = (
            pd.DataFrame({"feature": feature_cols, "value": X_in.iloc[0].values, "shap": sv})
            .assign(abs_shap=lambda d: d["shap"].abs())
            .sort_values("abs_shap", ascending=False)
            .head(12)
            .iloc[::-1]
        )
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        colors = ["#d62728" if v >= 0 else "#1f77b4" for v in contrib["shap"]]
        labels = [f"{r.feature} = {r.value:.3g}" for r in contrib.itertuples()]
        ax.barh(labels, contrib["shap"], color=colors)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_xlabel("SHAP Contribution to Fatigue Strength (MPa)")
        ax.set_title("Top 12 Feature Contributions for This Steel", fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Tempering Temperature Sweep (Fixed Chemistry)**")
        if (inputs["CT"] > 30) or (inputs["Ct"] > 0):
            tt_sweep = np.linspace(150, 250, 40)
        elif inputs["Tt"] <= 0:
            st.info("Selected sample is untempered (`Tt = 0`). Showing hypothetical Q&T tempering sweep assuming `Tt = 60 min`.")
            tt_sweep = np.linspace(500, 680, 40)
        else:
            tt_sweep = np.linspace(430, 680, 45)

        sweep_rows = []
        for tt in tt_sweep:
            r = dict(inputs)
            r["TT"] = float(tt)
            if r["Tt"] <= 0:
                r["Tt"] = 60.0
            sweep_rows.append(r)
        sweep_df = engineer_features(pd.DataFrame(sweep_rows))
        sweep_preds = model.predict(sweep_df[feature_cols])

        fig2, ax2 = plt.subplots(figsize=(6.4, 4.6))
        ax2.plot(tt_sweep, sweep_preds, color="#1d3557", linewidth=2.2, label="Predicted")
        ax2.fill_between(
            tt_sweep,
            sweep_preds - q_hat_90,
            sweep_preds + q_hat_90,
            color="#a8dadc",
            alpha=0.45,
            label="90% Conformal Band",
        )
        if tt_sweep.min() <= inputs["TT"] <= tt_sweep.max():
            ax2.scatter([inputs["TT"]], [pred], color="#d62728", s=70, zorder=5, label="Current Input")
        ax2.set_xlabel("Tempering Temperature TT (°C)")
        ax2.set_ylabel("Predicted Fatigue Strength (MPa)")
        ax2.set_title("Predicted Fatigue vs Tempering Temperature", fontweight="bold")
        ax2.legend(fontsize=8.5)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


if __name__ == "__main__":
    main()
