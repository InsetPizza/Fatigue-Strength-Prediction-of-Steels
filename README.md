# Fatigue Strength Prediction of Steels using Machine Learning, with Metallurgical Interpretation

An end-to-end, leakage-free materials-informatics pipeline predicting rotating-bending fatigue strength (MPa) of alloy, carbon, spring, and carburized steels from chemical composition, heat-treatment parameters, reduction ratio, and non-metallic inclusion ratings.

Every metric, table, and plot in this README was generated directly by running `python src/train.py` (fixed seed `42`) on the attached NIMS dataset (`data/data.csv`).

## TL;DR

| | |
| :--- | :--- |
| **Data** | 437 NIMS rotating-bending fatigue tests, 155 unique steel heats |
| **Best model** | SVR (RBF), tuned with nested GroupKFold |
| **Unseen-heat accuracy** | R² = 0.966, MAE = 22.3 MPa, RMSE = 31.9 MPa (nested GroupKFold) |
| **Leakage check** | Plain random KFold reports MAE = 16.4 MPa, which is 23% too optimistic for unseen heats |
| **Uncertainty** | 90% conformal intervals, 91.5% empirical coverage, about ±49 MPa wide |
| **Key physics recovered** | Higher tempering temperature lowers strength (about -98 MPa from 550 to 650 °C in Cr-Mo steel); Cr and Mo raise it |
| **Weak spots** | Carburized and high-Si spring steels (MAE about 46-50 MPa), where case depth and surface data are missing |
| **App** | Streamlit predictor with prediction intervals, out-of-range warnings and local SHAP |

---

## 1. Problem Statement

Rotating-bending fatigue testing is time-consuming and expensive, yet critical for qualifying structural, automotive, and industrial steel grades. This project asks:

1. Can machine learning predict fatigue strength for **unseen steel compositions/heats**—not merely interpolate between repeated tests of the same heat?
2. Do **metallurgy-informed engineered features** (tempering kinetics, carbon equivalent, alloy content, carburizing state, total inclusions) improve predictive accuracy?
3. Are the learned model relationships **consistent with physical metallurgy**, and where do predictions fail or carry high uncertainty?

---

## 2. Dataset Description (NIMS Steel Fatigue Data)

- **Size:** `437` laboratory rotating-bending specimens, `25` raw features + target `Fatigue` (MPa), **`0` missing values** (`Sl. No.` dropped).
- **Target range:** `225 – 1190 MPa` (mean `552.9 MPa`, std `186.6 MPa`).
- **Feature groups:**
  - **Processing (12):** `NT` (normalizing temp, °C), `THT`/`THt`/`THQCr` (through-hardening temp/time/cooling rate), `CT`/`Ct` (carburizing temp/time), `DT`/`Dt` (diffusion temp/time), `QmT` (quench media temp), `TT`/`Tt`/`TCr` (tempering temp/time/cooling rate).
  - **Composition (9, wt%):** `C`, `Si`, `Mn`, `P`, `S`, `Ni`, `Cr`, `Cu`, `Mo`.
  - **Hot working (1):** `RedRatio` (ingot-to-bar reduction ratio).
  - **Inclusions (3, area %):** `dA` (sulfide), `dB` (alumina/silicate), `dC` (globular oxide).
- **Heat-treatment regimes:**
  - Standard Q&T: `360` rows
  - Carburized (`CT > 30` or `Ct > 0`): `48` rows
  - Low-temp Q&T / Spring steels (`TT ≤ 500 °C`): `18` rows
  - Normalized-only (`THt = 0`, `Tt = 0`): `11` rows
- **Critical grouping structure:** Grouping identical compositions `(C, Si, Mn, P, S, Ni, Cr, Cu, Mo)` reveals only **`155` unique steel heats** (`17` heats of size 1, `6` of size 2, `120` of size 3, and `12` of size 4). Because most heats are tested across 3 tempering temperatures or 4 carburizing conditions, **plain random KFold leaks steel-heat identity across train and test sets**.

---

## 3. Methodology

### Metallurgy-Informed Feature Engineering (`src/features.py`)
1. **Hollomon–Jaffe Tempering Parameter (`HJP`):**  
   `HJP = (TT + 273.15) * (20 + log10(Tt / 60))` for tempered rows (`Tt > 0`), else `0.0`.  
   *Unit assumption:* `Tt` takes values `{0, 60, 120}`, representing **minutes** (1 h and 2 h tempering). Untempered normalized samples (`TT = 30 °C`, `Tt = 0`) are assigned `HJP = 0.0`.
2. **IIW Carbon Equivalent (`CE`):** `C + Mn/6 + (Cr + Mo)/5 + (Ni + Cu)/15`.
3. **Total Alloy Content (`total_alloy`):** `Si + Mn + Ni + Cr + Cu + Mo` (wt%, major alloying elements).
4. **Carburized Flag (`is_carburized`):** `1` if `CT > 30` or `Ct > 0`, else `0`.
5. **Total Inclusion Rating (`total_inclusions`):** `dA + dB + dC` (area %).

### Honest Validation & Nested Tuning (`src/evaluate.py`, `src/train.py`)
- **Primary validation:** Repeated **composition `GroupKFold`** (`5 repeats × 5 folds = 25 folds`), shuffling unique steel heats before assigning folds so no heat ever spans train and test.
- **Leakage benchmark:** Identical models evaluated on plain repeated random `KFold` (`5 × 5 = 25 folds`).
- **Hyperparameter tuning:** **Nested `GroupKFold`** (`2 repeats × 5 outer folds = 10 outer folds`; `RandomizedSearchCV` with `3` inner `GroupKFold` splits, `12` candidates strictly inside each training fold—zero tuning on test folds).
- **Uncertainty quantification:** Out-of-fold **CV Conformal Prediction** vs **Quantile Gradient Boosting** (nominal `90%` intervals).

---

## 4. Key Results

### A. Feature Ablation — Raw (25) vs Raw + Engineered (30) (5×5 Repeated GroupKFold)

| Model | Raw R² | Eng R² | ΔR² | Raw MAE (MPa) | Eng MAE (MPa) | ΔMAE (MPa) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge | 0.9376 | 0.9386 | +0.0010 | 29.74 | 29.48 | -0.25 |
| Random Forest | 0.9614 | 0.9579 | -0.0034 | 22.11 | 22.33 | +0.22 |
| Gradient Boosting | 0.9566 | 0.9579 | +0.0013 | 23.18 | 22.69 | -0.49 |
| XGBoost | 0.9588 | 0.9587 | -0.0001 | 22.94 | 22.20 | -0.74 |
| LightGBM | 0.9486 | 0.9501 | +0.0015 | 25.18 | 24.26 | -0.91 |

*Honest takeaway:* Engineered features reduced MAE on `LightGBM` (`-0.91 MPa`), `XGBoost` (`-0.74 MPa`), `Gradient Boosting` (`-0.49 MPa`), and `Ridge` (`-0.25 MPa`), while slightly hurting default `Random Forest` (`+0.22 MPa`). Single-feature ablations showed `Raw + CE` gave the largest RMSE improvement for `XGBoost` (`-1.03 MPa`) and `Gradient Boosting` (`-0.61 MPa`), while `Raw + HJP` gave the largest gain for `Ridge` (`-0.50 MPa` RMSE).

### B. Leakage Demonstration — Composition GroupKFold vs Random KFold (5×5 CV, untuned defaults)

| Model | GroupKFold R² | GroupKFold MAE (MPa) | GroupKFold RMSE (MPa) | GroupKFold MAPE (%) | Random KFold R² | Random KFold MAE (MPa) | Leakage ΔR² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost | 0.9587 ± 0.0215 | 22.20 ± 5.49 | 33.59 ± 9.43 | 3.85 ± 0.52 | 0.9834 ± 0.0049 | 15.41 ± 2.46 | **+0.0247** |
| Random Forest | 0.9579 ± 0.0226 | 22.33 ± 4.58 | 33.49 ± 7.87 | 3.89 ± 0.49 | 0.9778 ± 0.0077 | 18.45 ± 2.77 | **+0.0199** |
| Gradient Boosting | 0.9579 ± 0.0218 | 22.69 ± 4.89 | 33.69 ± 7.65 | 3.95 ± 0.50 | 0.9817 ± 0.0051 | 16.53 ± 2.52 | **+0.0238** |
| LightGBM | 0.9501 ± 0.0261 | 24.26 ± 5.70 | 36.52 ± 9.26 | 4.23 ± 0.66 | 0.9823 ± 0.0058 | 15.60 ± 2.67 | **+0.0322** |
| Lasso | 0.9439 ± 0.0258 | 27.87 ± 4.93 | 38.87 ± 7.61 | 4.83 ± 0.54 | 0.9607 ± 0.0105 | 25.51 ± 4.06 | **+0.0168** |
| Ridge | 0.9386 ± 0.0323 | 29.48 ± 4.68 | 40.13 ± 7.09 | 5.23 ± 0.55 | 0.9578 ± 0.0116 | 27.26 ± 3.79 | **+0.0192** |
| SVR (RBF) | 0.9371 ± 0.0280 | 28.50 ± 7.18 | 41.77 ± 12.56 | 5.14 ± 0.72 | 0.9750 ± 0.0089 | 19.22 ± 3.25 | **+0.0378** |
| MLP (Small) | 0.8440 ± 0.1232 | 46.43 ± 8.77 | 59.55 ± 11.01 | 8.77 ± 1.91 | 0.9148 ± 0.0684 | 38.70 ± 10.86 | **+0.0708** |
| Mean Baseline | -0.1235 ± 0.1792 | 129.27 ± 27.68 | 183.20 ± 45.25 | 23.66 ± 3.34 | -0.0269 ± 0.0392 | 128.54 ± 15.12 | **+0.0966** |

Even after tuning, the winning `SVR (RBF)` model drops from **Random KFold R² = 0.9834 ± 0.0057 (MAE = 16.40 MPa)** to **GroupKFold R² = 0.9633 ± 0.0212 (MAE = 21.42 MPa)** on 5×5 CV—showing that random splits underestimate real unseen-heat error by **23.4%**.

![Leakage Comparison](figures/leakage_comparison.png)

### C. Nested GroupKFold Tuned Model Comparison (2×5 Outer, 3 Inner Folds)

| Model | Nested R² | Nested MAE (MPa) | Nested RMSE (MPa) | Nested MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **SVR (RBF)** | **0.9662 ± 0.0139** | 22.29 ± 4.53 | **31.86 ± 6.86** | 4.00 ± 0.57 |
| XGBoost | 0.9596 ± 0.0230 | **21.99 ± 3.13** | 33.67 ± 5.89 | **3.86 ± 0.42** |
| Random Forest | 0.9576 ± 0.0267 | 22.63 ± 4.43 | 34.71 ± 8.17 | 3.90 ± 0.51 |
| Ridge | 0.9547 ± 0.0184 | 26.87 ± 5.11 | 36.88 ± 7.68 | 4.73 ± 0.58 |
| Gradient Boosting | 0.9535 ± 0.0292 | 23.57 ± 6.38 | 36.59 ± 10.47 | 4.00 ± 0.81 |
| LightGBM | 0.9534 ± 0.0276 | 24.00 ± 4.37 | 36.25 ± 7.19 | 4.14 ± 0.46 |

Final selected `SVR (RBF)` parameters (via full-data 5-fold GroupKFold): `C = 1000.0`, `gamma = 0.01`, `epsilon = 10.0`. On a small, smooth physical dataset (`437` rows), the regularized RBF kernel outperforms axis-aligned tree ensembles on both R² and RMSE with lower fold-to-fold variance.

![Predicted vs Actual and Residuals](figures/predicted_vs_actual_residuals.png)

### D. Error Analysis by Heat-Treatment Route & Steel Family (Nested OOF)

| Process Family | n | Mean Fatigue (MPa) | MAE (MPa) | RMSE (MPa) | MAPE (%) | Bias (MPa) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Q&T Low-Temp (Spring) | 18 | 765.4 | **50.0** | 66.2 | 6.36 | -22.2 |
| Carburized | 48 | 1004.1 | **46.2** | 60.9 | 4.59 | -7.3 |
| Normalized-only | 11 | 243.8 | 20.4 | 26.2 | 8.49 | +13.7 |
| Q&T Standard | 360 | 491.6 | **16.7** | 21.5 | 3.45 | +1.8 |

Largest absolute errors concentrate in **rare, high-strength regimes**—High-Si spring steels (`n = 12`, MAE `57.1 MPa`, max residual `+172.0 MPa`) and carburized steels (`n = 48`, MAE `46.2 MPa`, max residual `+170.6 MPa`)—where few heats are present and critical physical variables (case depth, surface carbon profile, retained austenite, shot-peening/residual stress, prior austenite grain size) are absent from the table.

### E. Uncertainty Quantification (Nominal 90% Prediction Intervals, GroupKFold)

| Method | Empirical Coverage | Mean Interval Width (MPa) | Notes |
| :--- | :---: | :---: | :--- |
| **CV Conformal (`SVR (RBF)`)** | **91.5% ± 5.1%** | **91.7 MPa** | Well-calibrated (`q̂ = ±48.8 MPa` final) |
| Quantile Gradient Boosting | 70.9% ± 11.6% | 137.4 MPa | Severely under-covers unseen heats |

Because standard split-conformal intervals use a constant width, most uncovered points occur above `700 MPa` (heteroscedastic residuals in spring and carburized steels). Locally adaptive (normalized) conformal prediction is a strong next improvement.

---

## 5. Metallurgical Interpretation

Out-of-fold permutation importance on **`SVR (RBF)`** ranks:
1. **`TT`** (`60.1 ± 10.3 MPa` ΔRMSE)
2. **`HJP`** (`35.5 ± 7.8 MPa` ΔRMSE) — engineered tempering parameter
3. **`Tt`** (`27.5 ± 10.6 MPa` ΔRMSE)
4. **`CE`** (`19.9 ± 6.7 MPa` ΔRMSE) — engineered carbon equivalent
5. **`C`** (`10.1 ± 3.8 MPa` ΔRMSE)

Complementing this with exact TreeSHAP on the best tree model (**`XGBoost`**):

![SHAP Summary](figures/shap_summary.png)

| Physical Factor | Model / Data Behavior | Matches Metallurgy? |
| :--- | :--- | :--- |
| **Tempering (`TT`, `HJP`)** | Strongly negative effect above `420 °C`; `r_Spearman(TT, Fatigue) = -0.511` in Q&T steels. Sensitivity sweep `550 → 650 °C` drops predicted strength by **`-98.1 MPa`** (Cr-Mo) and **`-83.0 MPa`** (Plain C). | **Yes** — matches martensite softening / carbide coarsening at higher tempering parameter. |
| **Carbon (`C`)** | Positive SHAP slope inside non-carburized steels (`-30` to `+40 MPa`, `r = +0.163`), yet *negative* overall (`r = -0.176`). | **Yes (with Simpson's paradox)** — carburized steels have low *core* C (`0.17–0.23%`) but the highest fatigue strength (`838–1190 MPa`) due to their carburized *surface case*. |
| **Cr & Mo (Hardenability)** | Strong positive correlations (`r_Cr = +0.633`, `r_Mo = +0.571`); Cr SHAP jumps from negative (`<0.25%`) to `+10–35 MPa` (`0.75–1.15%`), Mo jumps above `0.15%`. | **Yes** — matches increased hardenability, martensitic transformation depth, and temper resistance. |
| **Normalizing Temp (`NT`)** | **#1 SHAP feature in XGBoost (`90.9 MPa`)**, far ahead of `is_carburized`! | **Surprising (dataset proxy)** — all 48 carburized steels happen to have `NT = 930 °C`, so XGBoost uses `NT` as a regime splitter instead of the explicit carburizing features. |
| **Non-metallic inclusions (`dA+dB+dC`)** | Slight negative raw correlation (`r = -0.288`), but sensitivity sweep `0 → 0.16%` moves Cr-Mo **`+7.9 MPa`** (`524.6 → 532.5`) and Plain C **`-7.5 MPa`** (`410.7 → 403.2`)—both tiny relative to `±48.8 MPa` noise. XGBoost SHAP shows a small positive step `0.01 → 0.04%` then flat. | **Partially / Noisy** — inclusion levels are narrow (clean laboratory steels, mostly `≤ 0.16%`) and confounded with steel grade/batch (`r(inclusions, Cr) = -0.355`). Real fatigue-inclusion mechanics require inclusion *size/morphology* (√area) and wider cleanliness variation. |

![Sensitivity Analysis](figures/sensitivity_analysis.png)

---

## 6. Limitations

- **Small dataset & limited grades:** `437` rows covering `155` unique compositions; rare families (only `12` High-Si spring rows, `11` normalized-only rows) show higher GroupKFold error.
- **No extrapolation guarantee:** Both `SVR (RBF)` and tree ensembles degrade outside training chemistry/processing ranges. The Streamlit app flags out-of-range inputs explicitly.
- **Missing physical descriptors:** No hardness (HV/HRC), prior austenite grain size, retained austenite, carburized case depth, inclusion size distribution (√area), or surface residual stress/roughness.
- **Lab vs plant data:** NIMS specimens are small, polished rotating-bending bars tested under controlled laboratory conditions—industrial components require size, surface-finish, loading-mode, and reliability knockdown factors.
- **Constant-width conformal band:** Overall coverage is well-calibrated (`91.5%`), but high-strength spring/carburized specimens have wider residuals than standard Q&T steels.

---

## 7. Repository Structure

```text
├── data/
│   └── data.csv                  # NIMS steel fatigue dataset (437 rows, 27 cols)
├── src/
│   ├── __init__.py
│   ├── features.py               # Composition grouping, metallurgy FE, range validation
│   ├── evaluate.py               # Repeated GroupKFold vs KFold, nested CV, conformal/quantile
│   └── train.py                  # Full reproducible pipeline (python src/train.py)
├── notebooks/
│   ├── 01_eda.ipynb              # Executed EDA & leakage analysis notebook
│   └── 02_modeling.ipynb         # Executed modeling, error slicing & SHAP notebook
├── app/
│   └── app.py                    # Streamlit app with range warnings, intervals & local SHAP
├── models/                       # Saved SVR bundle, JSON metrics & CSV experiment tables
├── figures/                      # High-res (300 DPI) EDA, leakage, residual, SHAP & sweep plots
├── requirements.txt
└── README.md
```

---

## 8. How to Run

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Reproduce all experiments, tables, figures, and saved model
python src/train.py

# 3. Launch interactive prediction & SHAP app
streamlit run app/app.py
```

> The full pipeline takes several minutes (repeated and nested cross-validation). The app only needs the saved model in `models/` and runs without retraining.

---

## 9. Reproducibility Notes

- Fixed seed `42` throughout. `requirements.txt` pins `scikit-learn==1.7.1`, the version used to save `models/final_model.joblib`; other versions load the model with a warning.
- Results for Ridge, Random Forest and LightGBM reproduce exactly across environments. Boosted-tree results (XGBoost, Gradient Boosting) can shift by roughly 0.1-0.6 MPa MAE between library versions, which is well inside the fold-to-fold standard deviation reported above.
- The engineered-feature gains in Section 4A are small (under 1 MPa MAE) compared with fold-to-fold variation (about ±5 MPa), so they should be read as a modest, model-dependent improvement rather than a decisive one.

## 10. Data Source & Acknowledgment

The data is the NIMS (National Institute for Materials Science, Japan) steel fatigue dataset, widely distributed on Kaggle. It was originally analyzed in Agrawal et al., *Integrating Materials and Manufacturing Innovation* (2014), "Exploration of data science techniques to predict fatigue strength of steel from composition and processing parameters". All modeling, validation design, feature engineering and analysis in this repository are my own work.

## 11. License

MIT, see `LICENSE`.
