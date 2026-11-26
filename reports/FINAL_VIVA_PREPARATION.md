# ZERO C2 — FINAL VIVA PREPARATION & Q&A GUIDE

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*  

---

## 1. CORE DEFENSE PITCH (30 SECONDS)
"Good morning evaluators. Today we present **ZERO C2**, an Explainable AI cybersecurity analytics platform that detects botnet Command and Control traffic on enterprise network perimeters. Using a deduplicated XGBoost classifier, ZERO C2 achieves **99.79% accuracy** and **0.9999 ROC-AUC**, while cutting false alarms by **27.2%** via cost-sensitive learning. Crucially, it integrates both TreeSHAP and LIME explainability to make every security alert fully transparent to SOC analysts."

---

## 2. TOP 5 VIVA DEFENSE QUESTIONS & ANSWERS

### Q1. Why use NetFlow instead of full packet capture (PCAP)?
**Answer:** Full PCAP generates massive storage overhead and violates campus user privacy due to encrypted TLS/HTTPS traffic. NetFlow abstracts traffic into 11 lightweight metadata attributes (durations, ports, byte counts, states), reducing storage by over 95% while preserving behavioral anomaly detection capabilities.

### Q2. How did you reduce False Positives?
**Answer:** Through cost-sensitive learning. By adjusting class penalty weights (`class_weight={0:1, 1:10}`) and raising the decision threshold from 0.50 to 0.80 on our optimized Logistic Regression model, we achieved a verified **27.2% reduction in False Positives** (343 fewer false alarms).

### Q3. Why do SHAP and LIME disagree on XGBoost?
**Answer:** Our empirical consistency research revealed that Top-5 feature agreement between SHAP and LIME drops to **11.11%** on non-linear tree ensembles. SHAP relies on cooperative game theory (TreeShap) and focuses on categorical port splits, whereas LIME builds local linear surrogates focusing on continuous byte volume statistics. This proves that multi-method XAI is essential in SOC triage.

### Q4. Is there any data leakage in your evaluation?
**Answer:** No. We performed rigorous leakage audits: we deduplicated the dataset before training XGBoost, verified that zero conflicting labels exist for identical feature vectors, and evaluated all three models on an identical stratified test set (`N = 9,587`) where preprocessing transformers were fitted exclusively on the training split.

### Q5. What is the deployment architecture of ZERO C2?
**Answer:** ZERO C2 is packaged as an enterprise-grade Streamlit SOC dashboard with 9 interactive modules supporting batch CSV triage, manual flow inspection, model performance benchmarking, and real-time XAI forensics.
