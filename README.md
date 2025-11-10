# Child Marriage Prediction (NDHS 2022, ages 18–24)

This repository provides a reproducible notebook pipeline and a Streamlit prototype for predicting marriage before age 18, using interpretable features from the IR file. Training is unweighted; survey weights are used for prevalence and calibration summaries.

## Data & governance
- Input: `ph_ndhs2022_childmarriage_18_24.csv` (expected columns: `v012, v511, v106, v190, v025, v024, v005, v021, v022/v023`)
- Cohort: women aged 18–24
- Target: `child_marriage = 1 if v511 < 18 else 0`; set 0 if missing within 18–24
- Ethics: no row-level exports; aggregates only; keep raw files local; version artifacts

## Environment
Recommended packages:
- pandas, numpy, scikit-learn, matplotlib, joblib
- streamlit
- xgboost (optional), shap (optional)

Example install:
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -U pandas numpy scikit-learn matplotlib joblib streamlit xgboost shap
```

## Notebook
Open and run:
- `notebooks/child_marriage_prediction.ipynb`

Outputs (written to `artifacts/`):
- `model.joblib` (calibrated model)
- `preprocess.pkl` (preprocessing pipeline)
- `report.csv` (aggregates only)
- `figures/*.png` (calibration, etc.)

## Streamlit prototype
Launch locally:
```bash
streamlit run app/streamlit_app.py
```
Features:
- Loads `model.joblib`, `preprocess.pkl`, and `config/thresholds.json`
- Reads the same CSV locally (never exposes rows)
- Adjustable thresholds; aggregate metrics and band shares
- Displays saved figures from `artifacts/figures/`

## Thresholds
Editable without retraining:
- `config/thresholds.json`

## Notes
- If `xgboost`/`shap` are not installed, GBM/SHAP steps are skipped gracefully.
- Fairness slice metrics (AUC/PR-AUC by `v024`, `v190`, `v025`) can be added as a follow-up.


