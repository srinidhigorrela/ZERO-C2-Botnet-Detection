# ZERO C2 — MASTER ACADEMIC RESEARCH REPORT

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*  

**Application Name:** ZERO C2  
**Target Environment:** Enterprise / Campus Network Perimeter Defense  
**Dataset:** CTU-13 Scenario 9 NetFlow Dataset (Neris Botnet Capture)  
**Primary Technologies:** Python, Scikit-learn, XGBoost, SHAP, LIME, Streamlit, Plotly  

---

## 1. ABSTRACT
Modern enterprise and campus network perimeters face escalating threats from sophisticated botnets executing distributed denial-of-service (DDoS) campaigns, credential theft, and ransomware operations. Identifying botnet Command and Control (C2) communication is exceptionally challenging because malicious beacons intentionally mimic benign traffic through small packet bursts, intermittent intervals, and standard web/encrypted protocols (HTTP/HTTPS/IRC). 

This project introduces **ZERO C2**, an end-to-end Explainable Artificial Intelligence (XAI) cybersecurity analytics platform designed for network anomaly detection. ZERO C2 employs supervised machine learning models—specifically regularized Logistic Regression and extreme gradient boosted decision trees (XGBoost)—trained on the benchmark CTU-13 Scenario 9 NetFlow capture. 

To overcome the traditional "black-box" skepticism that hinders security analyst trust in automated intrusion detection, ZERO C2 integrates both **SHAP (Shapley Additive exPlanations)** and **LIME (Local Interpretable Model-agnostic Explanations)**. Furthermore, the project conducts an empirical investigation into the **stability and consistency** of these explainers across multiple random seeds and model families. The results demonstrate that while tuned Logistic Regression achieves a 27.2% reduction in false positives, XGBoost delivers superior detection precision (99.79% accuracy and 0.9999 ROC-AUC). Crucially, the research reveals that XAI agreement between SHAP and LIME drops to 11.11% on non-linear tree ensembles, highlighting the imperative of multi-method explainability in operational Security Operations Centers (SOCs).

---

## 2. INTRODUCTION & PROBLEM STATEMENT
Campus and enterprise networks are characterized by high device diversity and vast traffic volumes. When a host becomes compromised by malware, it establishes periodic or event-driven contact with remote attacker-controlled infrastructure—termed Command and Control (C2) servers.

Traditional signature-based intrusion detection systems (Snort, Suricata) fail against evolving, encrypted, or zero-day C2 channels. While machine learning detects complex anomalies, black-box models cause severe alert fatigue and lack decision justification. ZERO C2 solves this by combining high-precision XGBoost detection with dual SHAP/LIME explainability and a 27.2% reduction in false alarms.

---

## 3. DATASET & METHODOLOGY
- **Dataset:** CTU-13 Scenario 9 (`ctu13_scenario9_sample.csv`, 47,934 total records).
- **Features (11):** `Dur`, `Proto`, `Sport`, `Dir`, `Dport`, `State`, `sTos`, `dTos`, `TotPkts`, `TotBytes`, `SrcBytes`.
- **Models Evaluated:** Baseline Logistic Regression, Optimized Logistic Regression (`class_weight={0:1, 1:10}`, threshold 0.80), and Deduplicated XGBoost.

---

## 4. EXPERIMENTAL RESULTS SUMMARY
Under identical evaluation conditions on the test split (`N = 9,587`), Deduplicated XGBoost achieved **99.79% accuracy**, **0.9999 ROC-AUC**, and only **15 False Positives**. Optimized Logistic Regression successfully reduced False Positives by **27.2%**.

---

## 5. CONCLUSION
ZERO C2 bridges the gap between high-performance machine learning and operational cybersecurity triage, delivering a scientifically defensible, reproducible, and demonstration-ready perimeter defense analytics platform.
