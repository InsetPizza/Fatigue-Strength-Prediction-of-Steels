"""Feature definitions, composition grouping, and metallurgy-informed feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

RANDOM_SEED = 42

TARGET_COL = "Fatigue"
INDEX_COL = "Sl. No."
GROUP_COL = "group"

COMP_COLS: List[str] = ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]
PROCESS_COLS: List[str] = [
    "NT",
    "THT",
    "THt",
    "THQCr",
    "CT",
    "Ct",
    "DT",
    "Dt",
    "QmT",
    "TT",
    "Tt",
    "TCr",
]
INCLUSION_COLS: List[str] = ["dA", "dB", "dC"]
OTHER_COLS: List[str] = ["RedRatio"]

RAW_FEATURE_COLS: List[str] = PROCESS_COLS + COMP_COLS + OTHER_COLS + INCLUSION_COLS

ENGINEERED_FEATURE_COLS: List[str] = [
    "HJP",
    "CE",
    "total_alloy",
    "is_carburized",
    "total_inclusions",
]

ALL_FEATURE_COLS: List[str] = RAW_FEATURE_COLS + ENGINEERED_FEATURE_COLS

# Major alloying elements summed for total_alloy (wt%).
# Excludes C (tracked separately), Fe (balance), and tramp/impurity elements P, S.
ALLOY_SUM_COLS: List[str] = ["Si", "Mn", "Ni", "Cr", "Cu", "Mo"]

# Feature metadata for reporting and Streamlit UI
FEATURE_METADATA: Dict[str, Dict[str, str]] = {
    "NT": {"label": "Normalizing Temp (°C)", "unit": "°C", "group": "Processing"},
    "THT": {"label": "Through-Hardening Temp (°C)", "unit": "°C", "group": "Processing"},
    "THt": {"label": "Through-Hardening Time (min)", "unit": "min", "group": "Processing"},
    "THQCr": {"label": "Through-Hardening Cooling Rate (°C/s)", "unit": "°C/s", "group": "Processing"},
    "CT": {"label": "Carburizing Temp (°C)", "unit": "°C", "group": "Processing"},
    "Ct": {"label": "Carburizing Time (min)", "unit": "min", "group": "Processing"},
    "DT": {"label": "Diffusion Temp (°C)", "unit": "°C", "group": "Processing"},
    "Dt": {"label": "Diffusion Time (min)", "unit": "min", "group": "Processing"},
    "QmT": {"label": "Quenching Media Temp (°C)", "unit": "°C", "group": "Processing"},
    "TT": {"label": "Tempering Temp (°C)", "unit": "°C", "group": "Processing"},
    "Tt": {"label": "Tempering Time (min)", "unit": "min", "group": "Processing"},
    "TCr": {"label": "Tempering Cooling Rate (°C/s)", "unit": "°C/s", "group": "Processing"},
    "C": {"label": "Carbon C (wt%)", "unit": "wt%", "group": "Composition"},
    "Si": {"label": "Silicon Si (wt%)", "unit": "wt%", "group": "Composition"},
    "Mn": {"label": "Manganese Mn (wt%)", "unit": "wt%", "group": "Composition"},
    "P": {"label": "Phosphorus P (wt%)", "unit": "wt%", "group": "Composition"},
    "S": {"label": "Sulfur S (wt%)", "unit": "wt%", "group": "Composition"},
    "Ni": {"label": "Nickel Ni (wt%)", "unit": "wt%", "group": "Composition"},
    "Cr": {"label": "Chromium Cr (wt%)", "unit": "wt%", "group": "Composition"},
    "Cu": {"label": "Copper Cu (wt%)", "unit": "wt%", "group": "Composition"},
    "Mo": {"label": "Molybdenum Mo (wt%)", "unit": "wt%", "group": "Composition"},
    "RedRatio": {"label": "Reduction Ratio (ingot to bar)", "unit": "-", "group": "Processing"},
    "dA": {"label": "Sulfide Inclusions dA (area %)", "unit": "%", "group": "Inclusions"},
    "dB": {"label": "Alumina/Silicate Inclusions dB (area %)", "unit": "%", "group": "Inclusions"},
    "dC": {"label": "Oxide/Globular Inclusions dC (area %)", "unit": "%", "group": "Inclusions"},
    "HJP": {"label": "Hollomon-Jaffe Parameter", "unit": "K", "group": "Engineered"},
    "CE": {"label": "Carbon Equivalent (IIW)", "unit": "wt%", "group": "Engineered"},
    "total_alloy": {"label": "Total Alloy Content (Si+Mn+Ni+Cr+Cu+Mo)", "unit": "wt%", "group": "Engineered"},
    "is_carburized": {"label": "Carburized Flag (CT>30 or Ct>0)", "unit": "0/1", "group": "Engineered"},
    "total_inclusions": {"label": "Total Inclusions (dA+dB+dC)", "unit": "%", "group": "Engineered"},
}


def load_raw_data(data_path: str | Path = "data/data.csv") -> pd.DataFrame:
    """Load NIMS steel fatigue dataset and drop the row index column (`Sl. No.`)."""
    df = pd.read_csv(data_path)
    if INDEX_COL in df.columns:
        df = df.drop(columns=[INDEX_COL])
    return df


def assign_composition_groups(df: pd.DataFrame) -> pd.Series:
    """Assign an integer group ID to rows with identical chemical composition.

    Rows sharing identical (C, Si, Mn, P, S, Ni, Cr, Cu, Mo) represent the same
    steel heat tested under multiple heat-treatment conditions (e.g., different
    tempering temperatures). Grouping on composition prevents heat-level leakage
    across train/test splits.
    """
    return df.groupby(COMP_COLS, sort=True).ngroup().rename(GROUP_COL)


def infer_process_family(df: pd.DataFrame) -> pd.Series:
    """Classify each sample into a heat-treatment family for EDA and error slicing."""
    is_carb = (df["CT"] > 30) | (df["Ct"] > 0)
    is_norm_only = (~is_carb) & (df["THt"] == 0) & (df["Tt"] == 0)
    is_spring = (~is_carb) & (~is_norm_only) & (df["TT"] <= 500)
    family = np.where(
        is_carb,
        "Carburized",
        np.where(
            is_norm_only,
            "Normalized-only",
            np.where(is_spring, "Q&T Low-Temp (Spring)", "Q&T Standard"),
        ),
    )
    return pd.Series(family, index=df.index, name="process_family")


def infer_steel_grade_family(df: pd.DataFrame) -> pd.Series:
    """Broadly classify steel chemistry into metallurgical families for error analysis."""
    conditions = [
        (df["CT"] > 30) | (df["Ct"] > 0),
        df["Si"] >= 1.0,
        (df["Ni"] >= 1.5) & (df["Mo"] >= 0.1),
        df["Ni"] >= 2.0,
        (df["Ni"] >= 1.5) & (df["Mo"] < 0.1),
        (df["Cr"] >= 0.5) & (df["Mo"] >= 0.1),
        df["Cr"] >= 0.5,
        df["Mn"] >= 1.2,
    ]
    labels = [
        "Carburizing Alloy Steel",
        "High-Si Spring Steel",
        "Ni-Cr-Mo (SNCM-type)",
        "Ni-Cr (SNC-type)",
        "Ni-Cr (SNC-type)",
        "Cr-Mo (SCM-type)",
        "Cr (SCr-type)",
        "C-Mn (SMn-type)",
    ]
    return pd.Series(
        np.select(conditions, labels, default="Plain Carbon (S-C)"),
        index=df.index,
        name="steel_family",
    )


def compute_hollomon_jaffe(tt_c: pd.Series | np.ndarray, tt_min: pd.Series | np.ndarray) -> np.ndarray:
    """Compute the Hollomon-Jaffe tempering parameter (HJP).

    Formula:
        HJP = T_K * (20 + log10(t_h))
    where:
        T_K = TT + 273.15  (tempering temperature in Kelvin)
        t_h = Tt / 60.0    (tempering time in hours; dataset Tt is in minutes: {0, 60, 120})

    Convention for untempered samples (`Tt <= 0`):
        log10(0) is undefined; physically no tempering took place (TT = 30 °C,
        Tt = 0 min in NIMS data), so HJP is set to 0.0 to cleanly separate
        untempered normalized samples from tempered samples.
    """
    tt_c_arr = np.asarray(tt_c, dtype=float)
    tt_min_arr = np.asarray(tt_min, dtype=float)
    tt_k = tt_c_arr + 273.15
    t_h = tt_min_arr / 60.0
    hjp = np.zeros_like(tt_k, dtype=float)
    tempered_mask = t_h > 0
    hjp[tempered_mask] = tt_k[tempered_mask] * (20.0 + np.log10(t_h[tempered_mask]))
    return hjp


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add metallurgy-informed engineered features without modifying raw columns.

    Engineered features (stateless row-wise transforms — zero target/split leakage):
        - HJP: Hollomon-Jaffe tempering parameter = (TT + 273.15) * (20 + log10(Tt/60))
          for Tt > 0, else 0.0. Unit assumption: Tt is recorded in minutes (0, 60, 120).
        - CE: IIW Carbon Equivalent = C + Mn/6 + (Cr + Mo)/5 + (Ni + Cu)/15.
        - total_alloy: Si + Mn + Ni + Cr + Cu + Mo (wt%, major alloying elements).
        - is_carburized: 1 if CT > 30 or Ct > 0 else 0.
        - total_inclusions: dA + dB + dC (total inclusion area %).
    """
    out = df.copy()
    out["HJP"] = compute_hollomon_jaffe(out["TT"], out["Tt"])
    out["CE"] = (
        out["C"]
        + out["Mn"] / 6.0
        + (out["Cr"] + out["Mo"]) / 5.0
        + (out["Ni"] + out["Cu"]) / 15.0
    )
    out["total_alloy"] = out[ALLOY_SUM_COLS].sum(axis=1)
    out["is_carburized"] = ((out["CT"] > 30) | (out["Ct"] > 0)).astype(int)
    out["total_inclusions"] = out[INCLUSION_COLS].sum(axis=1)
    return out


def compute_feature_ranges(df: pd.DataFrame, feature_cols: List[str] | None = None) -> Dict[str, Dict[str, float]]:
    """Compute min/max/median/q05/q95 ranges for input validation and extrapolation checks."""
    cols = feature_cols if feature_cols is not None else RAW_FEATURE_COLS
    ranges: Dict[str, Dict[str, float]] = {}
    for col in cols:
        s = df[col].astype(float)
        ranges[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "q05": float(s.quantile(0.05)),
            "q95": float(s.quantile(0.95)),
        }
    return ranges


def check_extrapolation_warnings(
    inputs: Dict[str, float], ranges: Dict[str, Dict[str, float]]
) -> List[str]:
    """Return human-readable warnings for any input outside training [min, max]."""
    warnings: List[str] = []
    for feat, val in inputs.items():
        if feat not in ranges:
            continue
        r = ranges[feat]
        if val < r["min"] or val > r["max"]:
            label = FEATURE_METADATA.get(feat, {}).get("label", feat)
            warnings.append(
                f"{label} = {val:.4g} is outside training range [{r['min']:.4g}, {r['max']:.4g}] (extrapolation risk)."
            )
    return warnings


def prepare_dataset(data_path: str | Path = "data/data.csv") -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load, engineer metallurgy features, and assign composition group IDs."""
    raw = load_raw_data(data_path)
    groups = assign_composition_groups(raw)
    engineered = engineer_features(raw)
    y = engineered[TARGET_COL].copy()
    return engineered, y, groups
