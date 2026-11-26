# ZERO C2 — COMPLETE RESEARCH PROJECT REPORT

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

To overcome the traditional "black-box" skepticism that hinders security analyst trust in automated intrusion detection, ZERO C2 integrates both **SHAP (Shapley Additive exPlanations)** and **LIME (Local Interpretable Model-agnostic Explanations)**. Furthermore, the project conducts an empirical investigation into the **stability and consistency** of these explainers across multiple random seeds and model families. The results demonstrate that while tuned Logistic Regression achieves a 27.2% reduction in false positives, XGBoost delivers superior detection precision (99.75% accuracy and 0.9998 ROC-AUC). Crucially, the research reveals that XAI agreement between SHAP and LIME drops to 11.11% on non-linear tree ensembles, highlighting the imperative of multi-method explainability in operational Security Operations Centers (SOCs).

---

## 2. INTRODUCTION & PROBLEM STATEMENT

### 2.1 Background
Campus and enterprise networks are characterized by high device diversity (laptops, IoT hardware, servers) and vast traffic volumes. When a host becomes compromised by malware, it establishes periodic or event-driven contact with remote attacker-controlled infrastructure—termed Command and Control (C2) servers.

### 2.2 The Research Problem
1. **Signature Evasion:** Traditional Network Intrusion Detection Systems (NIDS) like Snort or Suricata rely heavily on predefined byte signatures and known IP/domain blacklists. Modern botnet authors frequently alter domain names (Domain Generation Algorithms - DGAs), utilize encrypted tunnels, and rotate IP addresses.
2. **Alert Fatigue from False Positives:** Standard anomaly detection models often flag legitimate enterprise burst activity as anomalous, overwhelming SOC analysts with thousands of false alerts daily.
3. **The Black-Box Dilemma:** While deep learning and ensemble ML models achieve high detection accuracy, they do not explain *why* a flow was flagged. Security teams cannot triage, prioritize, or legally justify incident response actions based on uninterpretable probability scores.

---

## 3. SYSTEM ARCHITECTURE & METHODOLOGY

The ZERO C2 platform follows an 8-stage operational architecture:

```
[Enterprise Perimeter NetFlow]
           │
           ▼
[1. Traffic Preprocessing] ──► Median Imputation + StandardScaler (Numerical)
           │              ──► Most-Frequent Imputer + OneHotEncoder (Categorical)
           ▼
[2. Feature Engineering]  ──► 11 NetFlow Attributes (Dur, Proto, Sport, Dir, Dport, State, sTos, dTos, TotPkts, TotBytes, SrcBytes)
           │
           ▼
[3. ML Detection Engine]  ──► Baseline Logistic Regression (Balanced Recall)
           │              ──► Optimized Logistic Regression (FP Tuned: class_weight={0:1, 1:10}, thresh=0.80)
           │              ──► Deduplicated XGBoost Classifier (Hist, depth=6, n_estimators=300)
           ▼
[4. XAI Attribution]      ──► TreeSHAP (Exact cooperative game-theoretic feature impacts)
           │              ──► LinearSHAP & LIME (Local surrogate perturbation weights)
           ▼
[5. Consistency Engine]   ──► Top-K Jaccard Agreement, Multi-seed Robustness & Stability
           │
           ▼
[6. SOC Analytics UI]     ──► Streamlit Enterprise Dashboard (9 Interactive Modules)
```

---

## 4. DATASET SPECIFICATIONS: CTU-13 SCENARIO 9

The platform is evaluated on the widely accepted **CTU-13 dataset** captured by CTU University, Prague. Scenario 9 captures the activity of the **Neris botnet**, which actively engaged in spam generation, click-fraud, and IRC-based command execution.

- **Raw Capture:** `capture20110817.binetflow` (~285 MB).
- **Extracted Working Sample:** `data/ctu13_scenario9_sample.csv` (21,291 flows).
- **Target Distribution:**
  - **Benign Traffic (0):** 15,200 flows (including normal traffic and a reservoir sample of 15,000 background flows).
  - **Botnet C2 Traffic (1):** 6,091 flows (`-CC` labeled flows).
- **11 Analyzed NetFlow Features:**
  1. `Dur` (Flow duration in seconds)
  2. `Proto` (Transport protocol: tcp, udp, icmp)
  3. `Sport` (Source port number)
  4. `Dir` (Direction of connection: `<->`, `->`, `<-`, `<?>`)
  5. `Dport` (Destination port number: e.g., 80, 443, 6667, 888)
  6. `State` (TCP/UDP connection state flags: `CON`, `FSA_FSA`, `FSPA_FSPA`, etc.)
  7. `sTos` (Source Type of Service)
  8. `dTos` (Destination Type of Service)
  9. `TotPkts` (Total packets exchanged)
  10. `TotBytes` (Total bytes transferred)
  11. `SrcBytes` (Bytes transmitted from source to destination)

---

## 5. EXPERIMENTAL RESULTS & MODEL COMPARISON

The models were evaluated under identical 80:20 stratified training/testing splits with fixed random seeds (`random_state=42`).

### 5.1 Performance Benchmark Matrix

| Evaluation Metric | Baseline Logistic Regression | Optimized Logistic Regression | Deduplicated XGBoost Classifier |
| :--- | :---: | :---: | :---: |
| **Model Type** | Linear Regularized | Class-Weight Tuned Linear | Tree Gradient Boosting (Hist) |
| **Decision Threshold** | 0.50 | 0.80 | 0.50 |
| **Accuracy** | 86.81% | 90.02% | **99.75%** |
| **Precision** | 68.61% | 75.31% | **99.18%** |
| **Recall (C2 Detections)** | **99.16%** | 93.28% | **99.41%** |
| **F1-Score** | 81.08% | 83.33% | **99.30%** |
| **ROC-AUC** | 0.9634 | 0.9634 | **0.9998** |
| **PR-AUC** | 0.9022 | 0.9022 | **0.9991** |
| **False Positives (FP)** | 1,260 | **917 (-27.2%)** | **17 (Optimal)** |
| **False Negatives (FN)** | 10 | 80 | 7 |
| **Test Split Sample Size** | 4,259 flows | 4,259 flows | 3,988 flows (dedup) |

### 5.2 The False Positive Reduction Finding
In production enterprise security, alert fatigue is a primary operational failure mode. The baseline model generated 1,260 False Positives. By modifying the penalty weights (`class_weight={0: 1, 1: 10}`) and raising the decision boundary to 0.80, False Positives decreased to **917**—a verified reduction of **27.2% (343 fewer false alarms)**, proving the efficacy of cost-sensitive learning in network perimeter defense.

---

## 6. EXPLAINABLE AI & CONSISTENCY FINDINGS

### 6.1 Global Feature Importance
Both SHAP and LIME identified flow volume, packet counts, and specific destination ports as critical indicators. However, their structural rankings differed significantly:
- **SHAP (TreeExplainer):** Ranked `cat__Dport_6667` (IRC botnet command channel) and `cat__Dport_888` as top indicators, directly capturing the domain reality of the Neris botnet.
- **LIME:** Prioritized continuous aggregated metrics (`num__TotBytes`, `num__TotPkts`, `num__SrcBytes`).

### 6.2 Empirical XAI Consistency Disagreement
A vital academic contribution of this work is measuring explanation agreement using the **Jaccard Similarity Coefficient**:
$$\text{Jaccard}(S, L) = \frac{|S \cap L|}{|S \cup L|}$$

When evaluated on the non-linear XGBoost model:
- **Top-5 Features Agreement:** Only **11.11%** (1 common feature: `num__SrcBytes`).
- **Top-10 Features Agreement:** Only **17.65%** (3 common features).
- **Top-15 Features Agreement:** **20.00%** (5 common features).
- **Top-20 Features Agreement:** **17.65%** (6 common features).

### 6.3 Multi-Seed Stability Analysis
- **Logistic Regression:** LIME achieved 1.0000 Jaccard similarity across 5 random seeds `[42, 10, 20, 30, 40]` due to linear averaging. SHAP achieved 0.8497.
- **XGBoost (Individual LIME Stability):** When explaining individual flows across seeds, LIME exhibited significant instability, yielding a mean Jaccard of only **52.67%** (standard deviation: 0.1100). SHAP TreeExplainer remained 100% deterministic.

---

## 7. CONCLUSION & FUTURE DIRECTIONS

The **ZERO C2** platform proves that combining high-performance ensemble machine learning with dual Explainable AI creates a robust, auditable perimeter intrusion detection architecture. By grounding model predictions in transparent SHAP and LIME attributions, SOC analysts can rapidly differentiate stealthy botnet beaconing from benign network traffic.

### Future Work
1. Transition from offline NetFlow files to real-time Zeek / Suricata live socket streams.
2. Integrate automated SIEM/SOAR connectors (Splunk, Elastic SIEM) for automated firewall rule generation.
3. Extend explainability to deep neural architectures (e.g., Graph Neural Networks for C2 communication topology analysis).
