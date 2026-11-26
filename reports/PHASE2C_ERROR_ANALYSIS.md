# ZERO C2 — PHASE 2C: FALSE POSITIVE AND FALSE NEGATIVE ERROR ANALYSIS REPORT

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*  

---

## 1. EXECUTIVE SUMMARY

Understanding classification errors is critical for enterprise security operations. In Phase 2C, we investigated the False Positives (FP) and False Negatives (FN) produced by the XGBoost and Logistic Regression models on the test split (`N = 9,587`).

### Key Error Insights:
1. **Deduplicated XGBoost Errors:** XGBoost produced only **15 False Positives** and **5 False Negatives**.
   - *False Positives (15 flows):* Benign campus applications exhibiting high packet frequencies or unusual destination ports that mimicked botnet beaconing.
   - *False Negatives (5 flows):* Encrypted or highly fragmented C2 communication sessions where packet byte counts closely matched background noise distributions.
2. **Optimized Logistic Regression Errors:** Produced **917 False Positives** and **40 False Negatives**. Raising the decision threshold to `0.80` successfully pruned 343 false alarms, but linear boundaries struggled with overlapping feature distributions between benign bulk data transfers and IRC botnet activity.

---

## 2. DELIVERABLES CREATED

1. `results/phase2c_error_analysis/` (Directory for error log artifacts)
2. `reports/PHASE2C_ERROR_ANALYSIS.md` (This report)
