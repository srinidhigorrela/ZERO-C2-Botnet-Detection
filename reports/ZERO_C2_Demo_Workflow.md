# ZERO C2 — COMPLETE PROJECT DEMONSTRATION WORKFLOW

**Official Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense*  
**Application Name:** ZERO C2  
**Target Audience:** Evaluators, Professors, Recruiters, Cybersecurity Analysts  

---

## 1. PRE-DEMO CHECKLIST
1. Open terminal in the project directory: `c:\Users\Vinay\Botnet_C2_Project`
2. Activate Python environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Launch Streamlit application:
   ```powershell
   streamlit run app.py
   ```
4. Application opens in your browser at: `http://localhost:8501`

---

## 2. STEP-BY-STEP LIVE DEMO NARRATIVE

### STEP 1: HOME PAGE (THE FIRST IMPRESSION)
- **What to show:**
  - Point to the **Cyber Hero Banner**: Explain the project identity: *ZERO C2: Explainable AI-Powered Botnet Command & Control Detection*.
  - Show the **Perimeter Defense Telemetry Badge** (`● SYSTEM OPERATIONAL`) and the custom **Cyber Shield Radar SVG visual**.
  - Review the **Three Core Pillars**:
    1. *Intelligent Threat Detection* (XGBoost + Tuned Logistic Regression).
    2. *Explainable AI Investigation* (TreeSHAP + LIME Tabular).
    3. *Network Security Analytics* (Perimeter Triage & Benchmarks).
  - Highlight the **Platform Capabilities Grid** summarizing all analytical modules.
- **What to say:**  
  *"We designed ZERO C2 with an enterprise SOC visual identity. Rather than looking like a generic notebook script, it functions as a demonstration-ready security intelligence console."*

---

### STEP 2: DASHBOARD (SOC OPERATIONS CENTER)
- **What to show:**
  - Navigate to **📊 Dashboard** in the sidebar.
  - Review the **5 Top KPI Cards**:
    - Total Analyzed Flows: **21,291**
    - Benign Flows: **15,200 (71.4%)**
    - Detected C2 Flows: **6,091 (28.6%)**
    - XGBoost Test Accuracy: **99.75%**
    - Baseline Recall: **99.16%**
  - Point to the **Flow Distribution Donut Chart** (Normal vs. C2).
  - Point to the **Top Protocols Bar Chart** (TCP, UDP, ICMP composition).
  - Point to the **Destination Port Analysis** showing IRC port 6667 and HTTP port 80 as major channels.
  - Show the **Recent High-Priority Detections** preview table.
- **What to say:**  
  *"The Dashboard delivers real-time situational awareness over the CTU-13 Scenario 9 NetFlow capture, reflecting true machine learning predictions on realistic enterprise campus traffic."*

---

### STEP 3: ANALYZE TRAFFIC (BATCH UPLOAD & MANUAL INSPECTION)
- **What to show:**
  - Navigate to **📡 Analyze Traffic**.
  - **Tab 1: Batch NetFlow CSV Upload:**
    - Show the model selector (`Deduplicated XGBoost` vs. `Optimized Logistic Regression`) and threshold slider.
    - Click **"Download Test NetFlow Sample CSV"** to demonstrate immediate testing.
    - Drag and drop or upload the sample CSV.
    - Click **"🚀 Execute Security Analysis"**: Watch it instantly process the flows, display detection summaries, flag C2 traffic with confidence scores, and provide a **"Export Classified Results (CSV)"** button.
  - **Tab 2: Interactive Manual Flow Inspector:**
    - Switch to the **Manual Flow Inspector** tab.
    - Construct an interactive flow:
      - Protocol: `tcp`, Direction: `->`, Destination Port: `6667` (IRC), State: `FSA_FSA`, Packets: `4`, Total Bytes: `256`, Source Bytes: `128`.
      - Target Model: `Deduplicated XGBoost`.
      - Click **"🔍 Run Perimeter Inspection"**.
    - Watch the **Threat Risk Gauge (%)** swing into the red zone: **🚨 POTENTIAL BOTNET C2 ACTIVITY DETECTED** with exact confidence score!
- **What to say:**  
  *"Analysts can upload arbitrary NetFlow files for batch triage or manually craft suspect flows to test detection sensitivity on the live preprocessing pipeline."*

---

### STEP 4: SECURITY ALERTS (FORENSIC TRIAGE & XAI INVESTIGATION)
- **What to show:**
  - Navigate to **🚨 Security Alerts**.
  - Change the model selector between **Deduplicated XGBoost**, **Optimized Logistic Regression**, and **Baseline Logistic Regression** to show dynamic alert list updates.
  - Point to the KPI cards: Total Alerts, True C2, False Alerts, and Alert Precision.
  - In **Individual Alert XAI Investigator**:
    - Pick a flow from the dropdown.
    - Click **"⚡ Generate SHAP & LIME Attributions for Flow"**.
    - Show the **SHAP Feature Contributions** bar chart (TreeSHAP).
    - Show the **LIME Local Surrogates** bar chart.
    - Read out the **Security Analyst Plain-Language Verdict** explaining which features pushed the flow into C2 classification and which features opposed it.
  - Scroll down to the **Misclassified Traffic Forensics** tab to examine False Positives and False Negatives.
- **What to say:**  
  *"This is where XAI provides operational value. An alert is not just an opaque percentage; our dual explainers decompose the decision into concrete packet sizes, byte ratios, and port attributions."*

---

### STEP 5: MODEL PERFORMANCE (3-MODEL BENCHMARK)
- **What to show:**
  - Navigate to **📈 Model Performance**.
  - Review the **Comprehensive Performance Matrix** comparing all 3 models side-by-side.
  - Highlight the **False Positive Reduction Callout**:
    - Baseline LR: 1,260 FPs.
    - Optimized LR: 917 FPs (**-27.2% reduction / 343 fewer false alarms**).
    - XGBoost: Only **17 FPs** with **99.75% accuracy**.
  - Show the **Three Confusion Matrices** side-by-side.
  - Show the interactive **ROC Curve** and **Precision-Recall Curve** comparing all three models on the same plot.
- **What to say:**  
  *"Here we demonstrate our engineering rigour: cost-sensitive learning significantly mitigates false alarms on linear models, while our deduplicated XGBoost classifier sets the gold standard for perimeter detection."*

---

### STEP 6: EXPLAINABLE AI & SHAP-LIME CONSISTENCY (RESEARCH CORE)
- **What to show:**
  - Navigate to **🔍 Explainable AI**:
    - Show the **Global SHAP Summary Plot** and the top ranked feature table (`cat__Dport_6667` at rank 1).
    - Show the **LIME Benign vs. C2** local explanation plots.
  - Navigate to **⚖️ SHAP-LIME Consistency**:
    - Show the **Top-K Jaccard Similarity Chart**: Point out that for XGBoost, SHAP and LIME only agree **11.11% on Top-5 features** and **17.65% on Top-10 features**.
    - Review the **Multi-Seed Stability Experiments**:
      - Logistic Regression: LIME had 1.0000 Jaccard; SHAP had 0.8497.
      - XGBoost Individual LIME Instability: Mean Jaccard of only **52.67%** across seeds `[42, 10, 20, 30, 40]`.
- **What to say:**  
  *"This is our primary academic research contribution: We empirically prove that on non-linear ensemble models, SHAP and LIME diverge substantially. Relying on a single explainer can mislead SOC analysts."*

---

### STEP 7: TRAFFIC ANALYSIS & HOW IT WORKS
- **What to show:**
  - Navigate to **🌐 Traffic Analysis**:
    - Show log-scale Flow Duration distributions and the Scatter plot of Source Bytes vs. Packets.
    - Show the **Destination Port Condition Analysis** comparing Port 80 C2 traffic (514 records) with Non-Port-80 traffic (76 records).
  - Navigate to **📘 How It Works**:
    - Walk through the interactive **End-to-End Pipeline Architecture Workflow** diagram.
    - Review the 7 architectural layer cards and the technology stack breakdown.
- **What to say:**  
  *"To conclude, ZERO C2 combines high detection accuracy, false positive reduction, dual explainability, and a modern enterprise UI into a complete, publishable cybersecurity analytics platform."*
