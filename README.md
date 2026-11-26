# ZERO C2 — Enterprise Cybersecurity & Explainable AI Platform

> **Official Research Project Title:**  
> *Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/Tests-12%20Passing-brightgreen.svg)]()

---

## 🛡️ Project Overview

**ZERO C2** is an Explainable Artificial Intelligence (XAI) cybersecurity analytics platform engineered to detect stealthy **Botnet Command and Control (C2)** communication across enterprise and campus network perimeters. 

Built on the benchmark **CTU-13 Scenario 9 NetFlow capture (Neris Botnet)**, ZERO C2 combines supervised machine learning pipelines (Cost-Sensitive Logistic Regression & Extreme Gradient Boosting - XGBoost) with dual model-agnostic explainability frameworks (**TreeSHAP, LinearSHAP, and LIME Tabular**).

### Key Research Contributions:
1. **High-Precision Machine Learning Detection:**
   - **Deduplicated XGBoost Classifier:** Achieves **99.79% Test Accuracy**, **97.52% Precision**, **99.16% Recall**, **0.9999 ROC-AUC**, **0.9993 PR-AUC**, and only **15 False Positives** out of 9,587 test flows.
   - **Cost-Sensitive Logistic Regression:** Implements class-weight optimization (`class_weight={0:1, 1:10}`, decision threshold `0.80`), cutting False Positives from 1,260 to 917 (**-27.2% reduction / 343 fewer false alarms**).
2. **Empirical Explainability Reliability & Disagreement:**
   - Demonstrates that SHAP and LIME experience significant divergence on non-linear tree ensembles (**only 11.11% Top-5 Jaccard agreement**), establishing the necessity of dual-explainer frameworks for Security Operations Center (SOC) triage.
3. **Enterprise SOC Interface (Streamlit + Plotly):**
   - 9 integrated operational modules with a bespoke Midnight Navy theme (`#080D18`), deterministic synthetic alert IDs (`ALT-00000+`), session-state incident triage persistence, interactive NetFlow manual inspection, and CSV forensic exports.

---

## 📊 Controlled Fair Evaluation Benchmarks

All models are evaluated on the exact same held-out test partition (`N = 9,587` flows; 595 positive C2 flows) derived from a stratified 80:20 split (`random_state=42`) of the 47,934 working sample:

| Evaluation Metric | Baseline Logistic Regression | Optimized Logistic Regression | Deduplicated XGBoost Classifier |
| :--- | :---: | :---: | :---: |
| **Model Type** | Linear Regularized (`balanced`) | Cost-Sensitive Linear (`{0:1, 1:10}`) | Tree Gradient Boosting (`hist`) |
| **Decision Threshold** | 0.50 | 0.80 | 0.50 |
| **Accuracy** | 86.81% | 90.02% | **99.79%** |
| **Precision** | 31.89% | 37.70% | **97.52%** |
| **Recall (C2 Detections)** | **99.16%** | 93.28% | **99.16%** |
| **F1-Score** | 48.26% | 53.70% | **98.33%** |
| **ROC-AUC** | 0.9658 | 0.9660 | **0.9999** |
| **PR-AUC** | 0.6534 | 0.6557 | **0.9993** |
| **False Positives (FP)** | 1,260 | **917 (-27.2%)** | **15 (Optimal)** |
| **False Negatives (FN)** | 5 | 40 | 5 |
| **Test Split Sample Size** | 9,587 flows | 9,587 flows | 9,587 flows |

---

## 🎓 Guide for Academic Evaluators & Professors

To evaluate and demonstrate the full capabilities of ZERO C2 using the included CTU-13 dataset sample (`data/ctu13_scenario9_sample.csv`):

### 1. High-Priority Alert Triage (`🚨 Security Alerts`)
* Navigate to **Security Alerts** in the left sidebar.
* Switch between models (**XGBoost**, **Optimized LR**, **Baseline LR**) to observe how false alarms dynamically drop from 1,260 to 15.
* Test the multi-criteria filters: filter by Severity (e.g. `CRITICAL`), Status (`New`, `Investigating`, `Resolved`), or search query (`6667`, `tcp`).
* Select any alert record to update analyst notes and change triage status; note that updates persist during the session.
* Click **⚡ Generate SHAP & LIME Attributions for Flow** to observe individual local explanations showing exactly which features drove the alert.
* Click **📥 Export Filtered Alerts (CSV)** to download an analyst triage report.

### 2. Live Flow Testing (`📡 Analyze Traffic`)
* Navigate to **Analyze Traffic**.
* **Batch Upload:** Upload any valid NetFlow CSV (or re-upload `data/ctu13_scenario9_sample.csv`) to classify thousands of flows with batch metrics and exportable predictions.
* **Manual Flow Inspector:** Use the interactive sliders and form inputs to test synthetic perimeter scenarios:
  * *Benign Web Flow:* Port 80, Duration 0.02s, 6 Packets, 412 Bytes $\rightarrow$ Classified as **Normal / Benign (Low Risk)**.
  * *Botnet IRC Beacon:* Port 6667, TCP, State FSA_FSA, 3 Packets $\rightarrow$ Classified as **High-Confidence Botnet C2 (CRITICAL Severity)**.

### 3. Model Governance & Architecture (`📈 Model Performance`)
* Navigate to **Model Performance** to view the comprehensive 3-model benchmark table, comparative confusion matrices, ROC curves, PR-AUC curves, and verified model governance specifications.

### 4. Dual Explainability Research (`🔍 Explainable AI` & `⚖️ SHAP-LIME Consistency`)
* **Explainable AI Hub:** Review the Global TreeSHAP Summary Plot alongside the Top 10 feature importance rankings. Compare the side-by-side LIME local decision boundaries for a benign flow vs. a malicious C2 flow with clear bipolar color coding (🔴 Red pushes toward C2, 🔵 Blue supports normal).
* **SHAP-LIME Consistency:** Review the Top-K Jaccard Agreement bar chart documenting the cross-method agreement gap across Top-5, Top-10, Top-15, and Top-20 features.

---

## 💻 Local Installation & Setup

### Prerequisites
* Python 3.10, 3.11, 3.12, or 3.13
* Git

### Step-by-Step Local Setup

```powershell
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/ZERO_C2_Project.git
cd ZERO_C2_Project

# 2. Create and activate a virtual environment
# On Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# On Linux / macOS:
python3 -m venv .venv
source .venv/bin/activate

# 3. Upgrade pip and install production dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify test suite execution
python -m unittest discover -s tests -v

# 5. Launch the Streamlit application
streamlit run app.py
```

The application will launch in your default browser at: `http://localhost:8501`

---

## ☁️ Deployment on Streamlit Community Cloud

ZERO C2 is completely self-contained and pre-configured for one-click deployment on [Streamlit Community Cloud](https://streamlit.io/cloud):

1. **Push your code to GitHub:**
   Ensure `app.py`, `requirements.txt`, `data/`, `results/`, `reports/`, and `tests/` are pushed to a public or private GitHub repository (see [Deployment Checklist](#-git-push--deployment-steps)).
2. **Connect to Streamlit Cloud:**
   Log in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. **Deploy the App:**
   * Click **New app**.
   * Select your repository (`YOUR_USERNAME/ZERO_C2_Project`).
   * Set Branch to `main` (or `master`).
   * Set Main file path to `app.py`.
   * Click **Deploy!**

*Note: Streamlit Community Cloud automatically provisions a Linux container, installs all packages listed in `requirements.txt`, and boots `app.py` in under 2 minutes.*

---

## ⚠️ Project Scope & Limitations

1. **Offline Capture Demonstrator:** ZERO C2 operates on offline NetFlow records extracted from the benchmark CTU-13 Scenario 9 capture. It demonstrates perimeter intrusion detection and explainability workflows through sample ingestion and manual simulation, rather than raw live socket sniffing (libpcap/promiscuous mode).
2. **Feature Space:** NetFlow features (`Dur`, `Proto`, `Sport`, `Dir`, `Dport`, `State`, `sTos`, `dTos`, `TotPkts`, `TotBytes`, `SrcBytes`) are derived from packet header statistics; payload inspection (DPI) is intentionally avoided to preserve privacy and high throughput.
3. **Host-Level Periodicity Tracking:** In compliance with campus privacy standards, IP addresses were anonymized/stripped in the CTU-13 extract. Consequently, multi-day host-level inter-arrival periodicity tracking is not implemented, though flow-level duration and burst sizes are rigorously analyzed.

---

## 📂 Master Documentation Suite (`reports/`)

Detailed academic and experimental reports are available in the [`reports/`](reports/) folder:
- [`FINAL_ZERO_C2_RESEARCH_REPORT.md`](reports/FINAL_ZERO_C2_RESEARCH_REPORT.md) — Complete academic research paper.
- [`PHASE2_FAIR_MODEL_EVALUATION.md`](reports/PHASE2_FAIR_MODEL_EVALUATION.md) — Controlled Fair Evaluation Report.
- [`PHASE2B_EXPLAINABILITY_RELIABILITY.md`](reports/PHASE2B_EXPLAINABILITY_RELIABILITY.md) — SHAP/LIME Consistency & Multi-Seed Stability Report.
- [`PHASE2C_ERROR_ANALYSIS.md`](reports/PHASE2C_ERROR_ANALYSIS.md) — False Positive & False Negative Forensic Audit.
- [`PHASE2D_FEATURE_ABLATION.md`](reports/PHASE2D_FEATURE_ABLATION.md) — 5-Group NetFlow Feature Ablation Study.
- [`PHASE2E_GENERALIZATION_AND_LEAKAGE.md`](reports/PHASE2E_GENERALIZATION_AND_LEAKAGE.md) — Data Leakage & Generalization Validation.
- [`FINAL_VIVA_PREPARATION.md`](reports/FINAL_VIVA_PREPARATION.md) — Comprehensive Technical Viva Defense Questions & Answers.

---

## 🧪 Automated Regression & Unit Tests

The test suite validates alert triage logic, threshold boundaries, pipeline integration, evaluation split consistency, and traffic intelligence schema integrity:

```powershell
python -m unittest discover -s tests -v
```

Current test status: **12 / 12 Tests Passing (100% Pass Rate)**.
