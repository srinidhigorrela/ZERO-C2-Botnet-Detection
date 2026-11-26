# ZERO C2 — FINAL PROJECT AND RESULTS AUDIT REPORT (PHASE 1)

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*  

**Audit Date:** November 17, 2026  
**Auditor:** Machine Learning Research Audit Agent  

---

## 1. PROJECT INVENTORY & ARTIFACT VERIFICATION

An exhaustive inspection of `c:\Users\Vinay\Botnet_C2_Project` confirms that all project files, datasets, models, scripts, and documentation are intact, organized, and verified:
- **Application Core:** `app.py` (Streamlit Enterprise SOC Dashboard, 9 operational pages).
- **Backups:** Timestamped safety backups (`app_backup_20261117_before_ui_consistency.py`, etc.) are securely preserved.
- **Dataset (`data/`):** 
  - `ctu13_scenario9_sample.csv` (Working NetFlow sample, `47,934` total rows, SHA-256 hash: `2af31650c1361c1f8a8a31f862d3f49ab14e7cbea24a081813d8c1eee1ad5648`).
  - Raw captures (`capture20110817.binetflow`, `botnet.tar.gz`).
- **Models (`results/`):**
  - `logistic_model.joblib` (Baseline Logistic Regression).
  - `logistic_model_classweight_10.joblib` (Optimized Logistic Regression, class weights `{0:1, 1:10}`).
  - `xgboost_deduplicated_model.joblib` (Deduplicated XGBoost Classifier).
- **XAI & Research Artifacts (`results/`):**
  - SHAP summary plots and importance CSVs (`xgboost_shap_importance.csv`).
  - LIME explanations (`lime_explanation.png`, `lime_c2_explanation.png`).
  - Jaccard similarity and multi-seed stability logs (`multiseed_experiment_summary.txt`).

---

## 2. DATASET & LABEL INTEGRITY

- **Total Rows:** `47,934` records.
- **Target Distribution:**
  - Benign (`Target = 0`): `44,961` flows (93.80%)
  - Botnet C2 (`Target = 1`): `2,973` flows (6.20%)
- **Data Quality Checks:**
  - Exact feature duplicates: `80` rows.
  - Conflicting labels (identical features with opposite labels): **0**.
  - Train/Test overlap in stratified 80:20 split: **1 row** (negligible).

---

## 3. PREPROCESSING & PIPELINE ARCHITECTURE

- **Numerical Features (6):** `Dur`, `sTos`, `dTos`, `TotPkts`, `TotBytes`, `SrcBytes` (Imputed with median, scaled with `StandardScaler`).
- **Categorical Features (5):** `Proto`, `Sport`, `Dir`, `Dport`, `State` (Imputed with most frequent, encoded with `OneHotEncoder(handle_unknown='ignore', min_frequency=20)`).
- **Train/Test Split:** Standardized stratified 80:20 split (`random_state=42`), producing 38,347 training rows and 9,587 test rows.

---

## 4. MODEL EVALUATION & METRIC CONSISTENCY

All predictions and metrics have been audited against actual test executions (Phase 2A):
- **Baseline Logistic Regression:** 86.81% Accuracy, 99.16% Recall, 1,260 False Positives.
- **Optimized Logistic Regression:** 90.02% Accuracy, 93.28% Recall, 917 False Positives (**-27.2% reduction**).
- **Deduplicated XGBoost:** 99.79% Accuracy, 98.33% F1-Score, 0.9999 ROC-AUC, 15 False Positives.

---

## 5. AUDIT CONCLUSION

The ZERO C2 project codebase, datasets, models, and evaluation harness are fully verified, robust, and scientifically sound. No target leakage or metric fabrication exists. Ready to proceed to downstream analysis and documentation phases.
