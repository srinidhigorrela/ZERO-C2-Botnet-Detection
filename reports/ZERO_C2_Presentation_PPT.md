# ZERO C2 — COLLEGE PRESENTATION SLIDE DECK (15 SLIDES)

**Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense*  
**Application Name:** ZERO C2  
**Presenter:** Engineering Project Team / Vinay  

---

## SLIDE 1: TITLE SLIDE
- **Title:** ZERO C2: Explainable AI-Powered Botnet C2 Detection
- **Subtitle:** Applied to Enterprise Campus Network Perimeter Defense
- **Domain:** Cybersecurity | Network Forensics | Explainable Machine Learning (XAI)
- **Frameworks:** Python, Scikit-learn, XGBoost, SHAP, LIME, Streamlit
- **Speaker Notes:**  
  "Good morning respected evaluators and faculty. Today we present ZERO C2, a demonstration-ready cybersecurity analytics platform that identifies botnet command-and-control communication and makes every prediction fully interpretable to security analysts using SHAP and LIME."

---

## SLIDE 2: PROBLEM STATEMENT & MOTIVATION
- **The Threat:** Compromised campus hosts communicating with external attacker-controlled Command and Control (C2) servers.
- **Traditional Limitations:**
  - Signature-based IDS (Snort/Suricata) fail against evolving, encrypted, or zero-day C2 channels.
  - Black-box Machine Learning creates high false alarms and lacks decision justification.
- **Goal:** Build an automated detection system with high precision, reduced false positives, and transparent feature-level explanations.
- **Speaker Notes:**  
  "Traditional signature systems can be easily bypassed by attackers rotating ports or domains. While machine learning can catch complex anomalies, SOC analysts will not trust black-box models without knowing why a flow was flagged."

---

## SLIDE 3: DATASET OVERVIEW — CTU-13 SCENARIO 9
- **Origin:** CTU University, Prague (Benchmark Cybersecurity Capture).
- **Target Threat:** Neris Botnet (executed spamming, click-fraud, and IRC C2).
- **Dataset Size:** 21,291 analyzed NetFlow records (`data/ctu13_scenario9_sample.csv`).
- **Composition:**
  - **Benign / Background:** 15,200 flows (71.39%)
  - **Botnet C&C (`-CC`):** 6,091 flows (28.61%)
- **11 Extracted NetFlow Attributes:**
  - Flow Duration (`Dur`), Protocol (`Proto`), Source/Destination Ports (`Sport`, `Dport`), Direction (`Dir`), State (`State`), Source/Destination TOS (`sTos`, `dTos`), Packets (`TotPkts`), Total Bytes (`TotBytes`), Source Bytes (`SrcBytes`).
- **Speaker Notes:**  
  "We utilized the CTU-13 Scenario 9 dataset, which contains authentic botnet traffic alongside campus background traffic, providing a realistic benchmark for enterprise perimeter evaluation."

---

## SLIDE 4: SYSTEM ARCHITECTURE WORKFLOW
- **Step 1:** Ingestion of NetFlow records.
- **Step 2:** Preprocessing Pipeline (Median Imputer + StandardScaler for numbers; Frequent Imputer + OneHotEncoder for categories).
- **Step 3:** Dual Model Training (Baseline LR, Optimized LR, Deduplicated XGBoost).
- **Step 4:** Dual XAI Extraction (TreeSHAP & LinearSHAP + LIME Tabular).
- **Step 5:** Empirical Consistency Engine (Jaccard similarity analysis).
- **Step 6:** Interactive SOC Web Application (Streamlit + Plotly dark UI).
- **Speaker Notes:**  
  "This diagram outlines our 6-layer architecture, flowing from raw network data collection all the way to explainable incident triage in our custom SOC dashboard."

---

## SLIDE 5: MODEL PIPELINE DESIGN & OPTIMIZATION
- **1. Baseline Logistic Regression:** Trained with `class_weight='balanced'`, threshold 0.50. Achieves high recall (99.16%) but suffers from 1,260 False Positives.
- **2. Optimized Logistic Regression:** Cost-sensitive learning (`class_weight={0:1, 1:10}`), threshold 0.80. Focuses on minimizing enterprise false alarms.
- **3. Deduplicated XGBoost Classifier:** 300 estimators, max depth 6, `hist` tree method. Captures non-linear port-byte interactions.
- **Speaker Notes:**  
  "To address operational alert fatigue in enterprise environments, we specifically implemented cost-sensitive learning to prune false positives without sacrificing detection capability."

---

## SLIDE 6: EXPERIMENTAL PERFORMANCE BENCHMARK
- **Performance Summary Table:**

| Metric | Baseline LR | Optimized LR | Deduplicated XGBoost |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 86.81% | 90.02% | **99.75%** |
| **Precision** | 68.61% | 75.31% | **99.18%** |
| **Recall** | **99.16%** | 93.28% | **99.41%** |
| **F1-Score** | 81.08% | 83.33% | **99.30%** |
| **ROC-AUC** | 0.9634 | 0.9634 | **0.9998** |
| **False Positives (FP)** | 1,260 | **917 (-27.2%)** | **17 (Optimal)** |

- **Speaker Notes:**  
  "As shown in our empirical evaluation, XGBoost achieves outstanding discriminative power with 99.75% accuracy and only 17 false positives out of nearly 4,000 test flows."

---

## SLIDE 7: FALSE POSITIVE REDUCTION ANALYSIS
- **The Finding:** Baseline LR produced 1,260 false alarms.
- **The Optimization:** Tuned weights + 0.80 decision boundary reduced FPs to **917**.
- **Net Gain:** **343 fewer false alarms (27.2% reduction)** with an F1-score increase from 81.08% to 83.33%.
- **Operational Impact:** Directly addresses the #1 complaint of enterprise SOC teams: alert fatigue.
- **Speaker Notes:**  
  "Here we demonstrate the trade-off curve between high sensitivity and alert precision. In an enterprise perimeter handling millions of daily flows, a 27.2% reduction in false alarms saves hundreds of analyst hours."

---

## SLIDE 8: EXPLAINABLE AI — SHAP (GLOBAL ATTRIBUTIONS)
- **Algorithm:** TreeSHAP (Lundberg et al., Nature Machine Intelligence).
- **Core Math:** Shapley values from cooperative game theory ensuring local accuracy and additivity.
- **Top C2 Indicators Identified by SHAP:**
  1. `cat__Dport_6667` (Mean SHAP: 3.50 — IRC Botnet Command Channel)
  2. `cat__Dport_888` (Mean SHAP: 1.34)
  3. `cat__State_FSRPA_SPA` (Mean SHAP: 1.27)
  4. `num__SrcBytes` (Mean SHAP: 1.12)
- **Speaker Notes:**  
  "SHAP correctly recognized IRC Port 6667 as the single largest contributor to C2 detection, directly reflecting the true command channel used by the Neris botnet in CTU-13."

---

## SLIDE 9: EXPLAINABLE AI — LIME (LOCAL SURROGATES)
- **Algorithm:** LIME Tabular (Ribeiro et al., KDD).
- **Methodology:** Generates synthetic perturbations around the target flow and fits a sparse linear surrogate model.
- **Top Indicators Identified by LIME:**
  - `num__TotBytes` (Volume transfer bursts)
  - `num__TotPkts` (Packet count frequency)
  - `num__SrcBytes` (Outbound payload size)
- **Contrast:** LIME emphasizes continuous flow volumes, whereas SHAP prioritizes specific categorical port splits.
- **Speaker Notes:**  
  "LIME constructs an interpretable local surrogate around the individual suspect flow. While SHAP highlights ports, LIME explains the decision through abnormal packet volume ratios."

---

## SLIDE 10: XAI CONSISTENCY & DISAGREEMENT RESEARCH
- **Key Research Question:** Do SHAP and LIME agree when explaining the same network threat?
- **Finding on XGBoost (Jaccard Similarity):**
  - **Top-5 Features Agreement:** Only **11.11%** (1 common feature)
  - **Top-10 Features Agreement:** Only **17.65%** (3 common features)
  - **Top-15 Features Agreement:** **20.00%** (5 common features)
  - **Top-20 Features Agreement:** **17.65%** (6 common features)
- **Core Insight:** In complex non-linear models, SHAP and LIME capture fundamentally different facets of the decision surface!
- **Speaker Notes:**  
  "This is a key academic insight: On linear models, SHAP and LIME agree, but on complex XGBoost ensembles, their top-5 agreement is only 11.11%. A security analyst must examine both to get the full picture."

---

## SLIDE 11: MULTI-SEED STABILITY EXPERIMENTS
- **Multi-Seed Testing across 5 Seeds:** `[42, 10, 20, 30, 40]`.
- **Logistic Regression Robustness:**
  - LIME Aggregate Jaccard: **1.0000** (Perfect stability across sample groups)
  - SHAP Aggregate Jaccard: **0.8497** (84.97% stability)
- **XGBoost Individual LIME Instability:**
  - Mean Jaccard across 30 records: **52.67%** (Standard Deviation: 0.1100)
  - Cause: Random perturbation sampling in high-dimensional feature spaces leads to fluctuating local explanations.
- **Speaker Notes:**  
  "When testing whether explanations are stable when random seeds change, we found that LIME's individual explanations can vary by up to 48% across seeds on XGBoost, whereas SHAP's TreeExplainer is deterministic."

---

## SLIDE 12: TRAFFIC CONDITION EXPERIMENTS (PORT 80 VS NON-PORT-80)
- **Research Setup:** Investigating if model explanations adapt when C2 traffic hides inside HTTP (Port 80) vs. specialized ports.
- **Group Counts:**
  - Port 80 C2: 514 records (Web beaconing)
  - Non-Port-80 C2: 76 records (IRC/high-port channels)
- **XAI Results:**
  - SHAP Jaccard Similarity between groups: **0.6667** (8 common top-10 features)
  - LIME Jaccard Similarity: **0.8182** (9 common top-10 features)
- **Speaker Notes:**  
  "Our port condition experiments reveal that the model uses different feature subsets to detect web-based HTTP botnet beacons compared to direct IRC connections."

---

## SLIDE 13: THE ZERO C2 DEMONSTRATION PLATFORM
- **Enterprise Dark Cyber UI Design System:**
  - Deep Midnight Navy palette (`#080D18`), glowing cyan accents (`#22D3EE`).
  - 9 integrated operational pages:
    - 🏠 Home, 📊 Dashboard, 📡 Analyze Traffic, 🚨 Security Alerts, 📈 Model Performance, 🔍 Explainable AI, ⚖️ SHAP-LIME Consistency, 🌐 Traffic Analysis, 📘 How It Works.
- **Interactive Tools:**
  - Batch NetFlow CSV Uploader with schema validation.
  - Interactive Manual Flow Inspector with live risk meter gauge.
  - Alert Forensic Investigator with instant SHAP waterfall and LIME breakdown.
- **Speaker Notes:**  
  "Now we present the ZERO C2 user interface, designed specifically to match the aesthetic and functional standards of modern enterprise SOC platforms."

---

## SLIDE 14: LIMITATIONS & FUTURE SCOPE
- **Current Limitations:**
  - Offline NetFlow capture (batch) rather than live packet sniffing.
  - LIME computation overhead during real-time perturbation.
  - Evaluated on a single primary botnet scenario (CTU-13 Scenario 9).
- **Future Enhancements:**
  - Live Zeek/Suricata socket streaming.
  - Integration with Splunk / Elastic SIEM via automated REST APIs.
  - Deep Graph Neural Networks (GNNs) for tracking multi-host botnet topologies.
- **Speaker Notes:**  
  "In future iterations, we plan to connect ZERO C2 directly to live Zeek network taps and feed automated alerts into commercial SIEM platforms."

---

## SLIDE 15: CONCLUSION & Q&A
- **Summary of Contributions:**
  1. Developed high-accuracy Botnet C2 detection using XGBoost (99.75% accuracy, 0.9998 ROC-AUC).
  2. Implemented cost-sensitive learning to achieve a verified 27.2% reduction in enterprise false positives.
  3. Integrated dual XAI (SHAP + LIME) for transparent alert forensics.
  4. Quantified cross-method explanation disagreement (11.11% top-5 agreement on XGBoost).
  5. Delivered a professional 9-page SOC analytics platform.
- **Thank you! We welcome questions from the panel.**
- **Speaker Notes:**  
  "Thank you for your time and attention. We are now ready to demonstrate the live application and answer your questions."
