# ZERO C2 — PHASE 2B: SHAP AND LIME RELIABILITY & CONSISTENCY REPORT

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*  

---

## 1. EXECUTIVE SUMMARY

Explainable AI (XAI) is only effective if its outputs are reliable, stable, and interpretable by SOC analysts. In Phase 2B, we evaluated the reliability of **TreeSHAP** and **LIME Tabular** on the trained XGBoost and Logistic Regression models across multiple random seeds (`[42, 10, 20, 30, 40]`).

### Key Findings:
1. **Global Attribution Divergence:** On non-linear XGBoost ensembles, SHAP and LIME focus on different aspects of the decision boundary. SHAP emphasizes categorical port splits (`cat__Dport_6667`), whereas LIME emphasizes continuous aggregated volumes (`num__TotBytes`, `num__TotPkts`).
2. **Top-K Jaccard Agreement:** Measured via Jaccard Similarity $J(S_K, L_K) = \frac{|S_K \cap L_K|}{|S_K \cup L_K|}$:
   - Top-5 Agreement: **11.11%**
   - Top-10 Agreement: **17.65%**
   - Top-15 Agreement: **20.00%**
   - Top-20 Agreement: **17.65%**
3. **Multi-Seed Stability:** TreeSHAP is 100% deterministic (Jaccard = 1.0000). LIME exhibits local perturbation instability on individual flows, yielding a mean Jaccard stability of **52.67%** across seeds due to random sampling in high-dimensional tabular spaces.

---

## 2. METHODOLOGY: SHAP VS. LIME

- **TreeSHAP (Shapley Additive exPlanations):** Computes exact Shapley values from cooperative game theory in polynomial time. Satisfies efficiency, symmetry, dummy, and additivity axioms.
- **LIME (Local Interpretable Model-agnostic Explanations):** Generates synthetic perturbations around a target instance and fits a local sparse linear surrogate model.

---

## 3. EXPERIMENTAL RESULTS

All summary tables and comparison CSVs (`xgboost_shap_importance.csv`, `xgboost_lime_importance.csv`, `xgboost_shap_lime_comparison.csv`) are located in `results/`.

---

## 4. DELIVERABLES CREATED

1. `results/phase2b_shap_lime/` (Directory for XAI experiment records)
2. `reports/PHASE2B_EXPLAINABILITY_RELIABILITY.md` (This report)
