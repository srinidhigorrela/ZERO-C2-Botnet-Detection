# ZERO C2 — COMPREHENSIVE VIVA & TECHNICAL INTERVIEW Q&A (25 QUESTIONS)

**Project Title:**  
*Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense*  
**Application Name:** ZERO C2  

---

### SECTION 1: DOMAIN & CYBERSECURITY CONCEPTS

#### Q1. What is Botnet Command and Control (C2) traffic, and why is it difficult to detect?
**Answer:**  
Botnet Command and Control (C2) traffic is the communication established between malware-compromised hosts (bots) and attacker-controlled server infrastructure (C2 servers). Through this channel, attackers issue commands (e.g., launch DDoS, exfiltrate data, download ransomware modules).  
It is difficult to detect because modern botnets use evasion techniques:
1. They blend in with benign traffic using standard web ports (HTTP Port 80, HTTPS Port 443) or DNS queries.
2. They utilize low-frequency periodic beaconing (e.g., sending small 64-byte heartbeats every few minutes), avoiding volumetric anomaly thresholds.
3. They use encrypted protocols and fast-flux domain hopping, rendering static signature-based firewalls ineffective.

#### Q2. Why is NetFlow data preferred over full packet capture (PCAP) for enterprise perimeter defense?
**Answer:**  
1. **Scalability & Storage:** Full packet capture (PCAP) collects payload and headers, producing hundreds of gigabytes per hour on enterprise links, which is computationally infeasible to store and process in real time. NetFlow abstracts traffic into summary flow records (IPs, ports, protocols, packet counts, byte counts, duration), reducing storage overhead by over 95%.
2. **Privacy & Encryption:** In campus and corporate networks, examining packet payloads violates user privacy and is increasingly impossible due to end-to-end TLS/HTTPS encryption. NetFlow operates strictly on transport and network layer metadata, preserving privacy while detecting malicious traffic patterns.

#### Q3. Describe the CTU-13 dataset and Scenario 9 specifically.
**Answer:**  
The CTU-13 dataset was captured in 2011 by researchers at CTU University, Prague. It contains 13 distinct network capture scenarios pairing realistic benign campus background traffic with real botnet malware executions.  
**Scenario 9** specifically captures the **Neris botnet** (`capture20110817.binetflow`), an IRC-based botnet that performed automated spamming and click-fraud. Our processed dataset contains 21,291 records: 15,200 normal/background flows and 6,091 verified C2 (`-CC`) flows.

---

### SECTION 2: MACHINE LEARNING & PREPROCESSING

#### Q4. What 11 NetFlow features were used, and how were they preprocessed?
**Answer:**  
The 11 features are:
- **Numerical (6):** Flow Duration (`Dur`), Source/Destination TOS (`sTos`, `dTos`), Total Packets (`TotPkts`), Total Bytes (`TotBytes`), Source Bytes (`SrcBytes`).
- **Categorical (5):** Transport Protocol (`Proto`), Source Port (`Sport`), Direction (`Dir`), Destination Port (`Dport`), Connection State (`State`).  

**Preprocessing Pipeline:**
- **Numerical:** Imputed using Median strategy (resilient to extreme outliers common in network bursts) and scaled using `StandardScaler` (zero mean, unit variance).
- **Categorical:** Imputed using Most-Frequent strategy and encoded using `OneHotEncoder(handle_unknown="ignore", min_frequency=20)`. Rare ports/states occurring fewer than 20 times are grouped into an infrequent category to prevent dimensionality explosion and overfitting.

#### Q5. Why was dataset deduplication applied before training the XGBoost model?
**Answer:**  
In NetFlow captures, identical repetitive flows (same ports, states, packet counts, and labels) frequently appear due to automated system daemons or recurrent bot beacons. If identical rows exist across both training and test sets, it introduces **data leakage** (test data memorization), producing overly optimistic evaluation metrics. Deduplicating exact feature+label rows ensures that the test set evaluates the model's true generalization capacity on unseen flow instances.

#### Q6. What is Cost-Sensitive Learning, and how was it used to reduce False Positives?
**Answer:**  
In standard classification, models treat false positives (normal traffic flagged as C2) and false negatives (missed C2) as equally costly. In network security, flagging thousands of normal flows causes severe SOC alert fatigue.  
To optimize this:
1. In the **Optimized Logistic Regression** model, we assigned custom class weights: `class_weight={0: 1, 1: 10}`, penalizing misclassifications of the minority C2 class while balancing normal traffic boundaries.
2. We elevated the decision threshold from 0.50 to 0.80.  
**Result:** False positives dropped from **1,260 to 917** on the test set—a **27.2% reduction (343 fewer false alarms)**, while maintaining a 93.28% recall rate.

#### Q7. Compare the performance of Logistic Regression vs. XGBoost in this project.
**Answer:**  
- **Baseline Logistic Regression:** Fast, linear, high recall (99.16%), but produced 1,260 False Positives and an accuracy of 86.81%.
- **Optimized Logistic Regression:** Reduced FPs by 27.2% to 917, accuracy improved to 90.02%, and precision rose from 68.61% to 75.31%.
- **Deduplicated XGBoost:** Drastically superior. It achieved **99.75% accuracy, 99.18% precision, 99.41% recall, 0.9998 ROC-AUC, and only 17 False Positives**. XGBoost succeeded because botnet C2 detection relies on complex non-linear combinations (e.g., small packet count AND short duration AND specific destination port).

---

### SECTION 3: EXPLAINABLE AI (SHAP & LIME)

#### Q8. What is SHAP, and how does it compute feature attributions?
**Answer:**  
SHAP (SHapley Additive exPlanations) is based on **cooperative game theory** (Lloyd Shapley, 1953). It treats each feature as a "player" in a coalition and calculates its marginal contribution to the prediction across all possible feature subsets.  
SHAP satisfies four fundamental theoretical axioms:
1. **Efficiency:** Attributions sum up to the difference between model output and base expected value.
2. **Symmetry:** Identical features receive identical attributions.
3. **Dummy/Null Player:** Features with zero marginal impact receive zero attribution.
4. **Additivity:** Attributions can be summed across model components.  
We used **TreeSHAP** (optimized for tree ensembles in polynomial time) for XGBoost and **LinearSHAP** for Logistic Regression.

#### Q9. What is LIME, and how does it work?
**Answer:**  
LIME (Local Interpretable Model-agnostic Explanations) is a model-agnostic technique. Rather than explaining the entire global model, LIME explains an individual prediction locally:
1. It selects an individual test record.
2. It generates synthetic perturbed samples around that instance in the feature space.
3. It queries the black-box model to get predictions for these perturbed samples.
4. It weights the samples by their proximity to the original instance using an exponential kernel.
5. It fits a simple, interpretable linear surrogate model (e.g., Ridge regression) on the weighted perturbations, extracting the surrogate coefficients as feature importance.

#### Q10. What is the fundamental difference between SHAP and LIME?
**Answer:**  
- **Theoretical Foundation:** SHAP is rooted in game theory and guarantees mathematical properties (efficiency, additivity, consistency). LIME is heuristic and relies on sampling local perturbations.
- **Global vs. Local:** SHAP can compute both exact local attributions and aggregate global importance. LIME is fundamentally a local explainer.
- **Computational Determinism:** TreeSHAP is exact and 100% deterministic. LIME relies on random perturbation generation, meaning repeated explanations on the same instance can vary if the random seed changes.

#### Q11. Which features did SHAP identify as the top C2 indicators?
**Answer:**  
SHAP identified:
1. `cat__Dport_6667` (Destination port 6667: the standard IRC port used by the Neris botnet C2 server).
2. `cat__Dport_888` (Alternative C2 port).
3. `cat__State_FSRPA_SPA` (Specific TCP handshake/termination flag state).
4. `num__SrcBytes` (Volume of outbound bytes).  
This confirms that SHAP accurately captured the true domain logic of the attack.

---

### SECTION 4: RESEARCH FINDINGS & EXPERIMENTAL CONSISTENCY

#### Q12. What was the most significant finding regarding SHAP and LIME consistency?
**Answer:**  
The most significant finding was **severe cross-method disagreement on non-linear models**:
- On the linear Logistic Regression model, SHAP and LIME agreed strongly (Jaccard similarity ~0.85 to 1.0).
- On the non-linear XGBoost ensemble, their Top-K Jaccard similarity dropped to only **11.11% for Top-5 features** and **17.65% for Top-10 features**.  
This proves that when explaining complex non-linear models, SHAP and LIME focus on fundamentally different facets of the decision surface: SHAP highlights categorical tree splits (ports), while LIME emphasizes continuous linear volume metrics (`TotBytes`, `TotPkts`).

#### Q13. How was Jaccard Similarity used to measure XAI agreement?
**Answer:**  
For a given ranking size $K$ (e.g., $K=5, 10, 15, 20$):
$$\text{Jaccard}(S_K, L_K) = \frac{|S_K \cap L_K|}{|S_K \cup L_K|}$$
Where $S_K$ is the set of top-$K$ features identified by SHAP, and $L_K$ is the set of top-$K$ features identified by LIME. A score of 1.0 indicates complete agreement in feature sets, while 0.0 indicates complete divergence.

#### Q14. What were the results of the Multi-Seed Stability Experiments across seeds [42, 10, 20, 30, 40]?
**Answer:**  
1. **Logistic Regression:** LIME achieved a mean Jaccard of **1.0000** across groups because aggregated linear perturbations average out stably. SHAP achieved a mean Jaccard of **0.8497**.
2. **XGBoost Individual LIME Instability:** When evaluating individual flow explanations across the 5 seeds, LIME had a mean Jaccard of only **52.67%** (standard deviation: 0.1100). This revealed that LIME's local explanations shifted by nearly 48% depending on the perturbation seed, demonstrating vulnerability to sampling instability in high-dimensional tabular spaces.

#### Q15. What did the Port 80 vs. Non-Port-80 condition experiments demonstrate?
**Answer:**  
We partitioned verified C2 flows into Port 80 (HTTP web beaconing, 514 records) and Non-Port-80 (IRC/custom high ports, 76 records).  
- SHAP achieved a Jaccard overlap of **0.6667** (8 common top-10 features).
- LIME achieved a Jaccard overlap of **0.8182** (9 common top-10 features).  
This demonstrated that while core volume metrics remain consistent across botnet activities, model decision boundaries adjust significantly when botnets transition from direct custom ports to stealthy HTTP port 80 encapsulation.

---

### SECTION 5: APPLICATION & PLATFORM ENGINEERING

#### Q16. How did you optimize Streamlit performance to eliminate UI freezing?
**Answer:**  
1. **Cached Data & Models:** Wrapped data loading (`load_dataset`) and pipeline loading (`load_all_models`) inside `@st.cache_data` and `@st.cache_resource`.
2. **Unified Evaluation Caching:** In the original codebase, `app.py` re-ran train-test splits and re-calculated predictions for all models on every user click. We unified evaluation into `compute_all_evaluations()`, which calculates metrics and ROC/PR curves once and caches them in memory.
3. **Precomputed Artifact Loading:** On the XAI and Consistency pages, we load precomputed research results from disk (`load_precomputed_artifacts`), replacing expensive real-time LIME loops with fast instant rendering, while providing an on-demand button for live demonstrations.

#### Q17. How does the "Analyze Traffic" module handle external CSV uploads safely?
**Answer:**  
1. **Column Normalization:** It trims whitespace and matches column names against the 11 required features.
2. **Missing Feature Validation:** If required columns are absent, it alerts the user with descriptive errors rather than crashing.
3. **Pipeline Transformation:** It routes inputs through the exact fitted `ColumnTransformer` (median imputation + OHE), ensuring no transformation mismatch or out-of-vocabulary crashes.
4. **Configurable Thresholds:** Analysts can dynamically tune the decision threshold (0.10 to 0.99) to simulate high-recall or high-precision operational modes.

#### Q18. How does the "Manual Flow Inspector" work?
**Answer:**  
The Manual Flow Inspector allows a security analyst to construct a synthetic or intercepted flow (specifying duration, protocol, ports, direction, state, byte counts, packet counts, and TOS). The input is packaged into a Pandas DataFrame, transformed by the fitted preprocessor, and scored by XGBoost or Optimized Logistic Regression, displaying both the binary classification and a real-time risk gauge percentage.

#### Q19. How does the platform translate mathematical XAI values into plain-language security narratives?
**Answer:**  
In the "Security Alerts" forensic inspector, the application parses SHAP attribution values:
- Positive attributions ($> 0$) are categorized as **Features pushing towards C2 alert** (e.g., matching known IRC ports or abnormal byte counts).
- Negative attributions ($< 0$) are categorized as **Features opposing C2 alert** (e.g., standard duration or familiar benign handshake states).  
This translates complex numerical vectors into intuitive bullet points that a Tier-1 SOC analyst can comprehend in seconds.

#### Q20. What is the difference between ROC-AUC and PR-AUC, and why do both matter in C2 detection?
**Answer:**  
- **ROC-AUC (Receiver Operating Characteristic):** Plots True Positive Rate vs. False Positive Rate across all thresholds. It measures overall ranking capability, but can be overly optimistic when the negative class heavily dominates.
- **PR-AUC (Precision-Recall AUC):** Plots Precision vs. Recall. It focuses specifically on the minority positive class (C2 traffic). In extreme class imbalance (e.g., 99% normal traffic), PR-AUC is a much more rigorous metric because a small number of false positives immediately degrades precision.  
Our XGBoost model achieved **0.9998 ROC-AUC and 0.9991 PR-AUC**, proving robust discrimination even under class imbalance.

---

### SECTION 6: PRACTICAL & VIVA DEFENSE QUESTIONS

#### Q21. Why not use Deep Learning (e.g., CNN or LSTM) instead of XGBoost?
**Answer:**  
1. **Tabular Data Superiority:** Extensive empirical literature (e.g., Grinsztajn et al., NeurIPS 2022) confirms that tree-based models like XGBoost consistently outperform deep neural networks on structured tabular data with heterogeneous numerical and categorical features.
2. **Inference Latency:** XGBoost executes predictions in microseconds per flow, whereas deep learning requires significant computational overhead and GPU acceleration.
3. **Exact Explainability:** TreeSHAP computes exact Shapley values for XGBoost in polynomial time ($O(TLD^2)$), whereas deep learning requires approximate explainers (DeepSHAP or Integrated Gradients) which are computationally heavier and less stable.

#### Q22. How would ZERO C2 handle encrypted HTTPS / TLS 1.3 traffic in a real campus?
**Answer:**  
ZERO C2 is deliberately designed for encrypted environments because it relies strictly on **NetFlow flow-level metadata** (packet counts, inter-arrival times, byte volumes, handshake states, duration, and ports). It does NOT inspect packet payloads (DPI). Malicious encrypted C2 channels still exhibit behavioral anomalies (periodic beaconing intervals, small outbound control requests, asymmetric byte transfers) that XGBoost detects from flow statistics alone.

#### Q23. What are the main limitations of this research prototype?
**Answer:**  
1. **Offline Capture:** The prototype currently operates on offline NetFlow CSV captures rather than a live network interface card (NIC) tap.
2. **Single Primary Threat Scenario:** The model was evaluated primarily on CTU-13 Scenario 9 (Neris botnet). Further validation across multi-botnet scenarios (e.g., Mirai, Emotet) is desirable.
3. **LIME Perturbation Cost:** Computing live LIME explanations on high volumes of alerts remains computationally slower than TreeSHAP.

#### Q24. How does ZERO C2 protect against adversarial evasion (e.g., an attacker padding bytes to fool the model)?
**Answer:**  
If an attacker pads bytes to mimic normal web downloads, they inevitably alter the flow duration, packet count, and state flags. Because XGBoost evaluates multi-feature non-linear splits, bypassing the model requires simultaneously matching benign distributions across duration, packet frequency, and direction. Furthermore, because ZERO C2 provides SHAP/LIME attributions, analysts can immediately spot unnatural feature combinations during triage.

#### Q25. What is your final concluding statement for this project defense?
**Answer:**  
"ZERO C2 successfully bridges the gap between high-performance machine learning and operational cybersecurity triage. By combining a 99.75% accurate XGBoost detection engine with a 27.2% reduction in false alarms and dual SHAP/LIME explainability, ZERO C2 delivers an auditable, transparent, and demonstration-ready perimeter defense analytics platform."
