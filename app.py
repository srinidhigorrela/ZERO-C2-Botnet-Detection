import os
import re
import textwrap
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from scipy import sparse

import shap
from lime.lime_tabular import LimeTabularExplainer

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)

# ==============================================================================
# HUMAN-READABLE FEATURE NAME MAPPING FOR XAI VISUALIZATIONS
# ==============================================================================

def humanize_feature_name(raw_name: str) -> str:
    """Convert sklearn pipeline feature names and LIME conditions to analyst-friendly labels.

    Examples:
        cat__Dport_6667        ->  Dest Port: 6667 (IRC)
        num__SrcBytes          ->  Source Bytes
        cat__State_FSPA_FSPA   ->  TCP State: FSPA_FSPA
        cat__Dir_   ->         ->  Direction: Outbound (->)
        cat__State_FSA_FSA <= 0->  TCP State: FSA_FSA <= 0
    """
    s = str(raw_name).strip()
    PORT_LABELS = {
        "80": "HTTP", "443": "HTTPS", "53": "DNS", "6667": "IRC",
        "888": "Alt-HTTP", "6881": "BitTorrent", "993": "IMAPS",
        "5222": "XMPP", "13363": "Custom", "27031": "Steam P2P",
        "7525": "P2P", "12114": "High Port"
    }
    DIR_LABELS = {
        "->": "Outbound (->)",
        "<->": "Bidirectional (<->)",
        "<-": "Inbound (<-)",
        "<?>": "Unknown (<?>)",
        "?>": "Unknown (?>)",
        "_->": "Asymmetric (->_)"
    }

    # Handle LIME conditions containing operators (e.g., "cat__State_FSA_FSA <= 0.00")
    match = re.search(r'(num|cat)__[A-Za-z0-9_]+', s)
    if match and match.group(0) != s:
        token = match.group(0)
        return s.replace(token, humanize_feature_name(token))

    if s.startswith("num__"):
        core = s[5:]
        METRIC_NAMES = {
            "Dur": "Flow Duration (sec)",
            "TotPkts": "Total Packets",
            "TotBytes": "Total Bytes",
            "SrcBytes": "Source Bytes",
            "sTos": "Source ToS",
            "dTos": "Dest ToS",
        }
        return METRIC_NAMES.get(core, core)

    if s.startswith("cat__"):
        core = s[5:]
        if core.startswith("Dport_"):
            port = core[6:]
            if port == "infrequent_sklearn":
                return "Dest Port: Other (Rare)"
            label = PORT_LABELS.get(port, "")
            return f"Dest Port: {port}" + (f" ({label})" if label else "")
        if core.startswith("Sport_"):
            port = core[6:]
            if port == "infrequent_sklearn":
                return "Src Port: Other (Rare)"
            label = PORT_LABELS.get(port, "")
            return f"Src Port: {port}" + (f" ({label})" if label else "")
        if core.startswith("Proto_"):
            proto = core[6:]
            if proto == "infrequent_sklearn":
                return "Protocol: Other (Rare)"
            return f"Protocol: {proto.upper()}"
        if core.startswith("State_"):
            state = core[6:]
            if state == "infrequent_sklearn":
                return "TCP State: Other (Rare)"
            return f"TCP State: {state}"
        if core.startswith("Dir_"):
            dir_val = core[4:].strip()
            if dir_val == "infrequent_sklearn":
                return "Direction: Other (Rare)"
            return f"Direction: {DIR_LABELS.get(dir_val, dir_val)}"
        return core
    return s

# Verified Empirical LIME weights from the benchmark case studies (results/lime_explanation.png & lime_c2_explanation.png)
LIME_BENIGN_LOCAL_WEIGHTS = [
    ("cat__State_FSA_FSA", -0.045),
    ("cat__Proto_udp", -0.040),
    ("cat__State_FSPA_FSPA", 0.036),
    ("cat__Dport_443", -0.031),
    ("cat__Dir_  <->", -0.026),
    ("cat__Dport_53", -0.025),
    ("cat__Dir_   ->", 0.022),
    ("cat__State_CON", -0.021),
    ("cat__Dport_80", 0.019),
    ("cat__Proto_tcp", 0.017)
]

LIME_C2_LOCAL_WEIGHTS = [
    ("cat__State_FSA_FSA", -0.051),
    ("cat__Proto_udp", -0.048),
    ("cat__Dport_443", -0.031),
    ("cat__State_FSPA_FSPA", 0.029),
    ("cat__Dport_53", -0.024),
    ("cat__Dport_80", 0.022),
    ("cat__State_CON", -0.020),
    ("cat__Dir_  <->", -0.017),
    ("cat__Dir_   ->", 0.016),
    ("cat__Proto_tcp", 0.010)
]

def create_local_explanation_figure(data_pairs, title, subtitle, flow_type="benign", x_range=(-0.06, 0.045)):
    """
    Generate an analyst-ready, interactive Plotly horizontal bar chart for local explanations.
    Fixes misleading "class C&C" titles, adds humanized feature labels, consistent bipolar coloring,
    and symmetric axis ranges for direct side-by-side comparison.
    """
    df = pd.DataFrame(data_pairs, columns=["Raw_Feature", "Weight"])
    df["Display_Name"] = df["Raw_Feature"].apply(humanize_feature_name)
    df["Impact"] = np.where(df["Weight"] >= 0, "Elevates C2 Risk (+)", "Supports Normal (-)")
    df["Color"] = np.where(df["Weight"] >= 0, "#EF4444", "#3B82F6")
    df = df.sort_values(by="Weight", ascending=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["Weight"],
        y=df["Display_Name"],
        orientation="h",
        marker=dict(
            color=df["Color"],
            line=dict(color="rgba(255,255,255,0.15)", width=1)
        ),
        text=[f"{w:+.3f}" for w in df["Weight"]],
        textposition="outside",
        textfont=dict(size=11, color="#E2E8F0"),
        cliponaxis=False,
        customdata=np.stack((df["Raw_Feature"], df["Impact"]), axis=-1),
        hovertemplate="<b>%{y}</b><br>Technical Feature: <code>%{customdata[0]}</code><br>Local LIME Weight: <b>%{x:+.4f}</b><br>Direction: <b>%{customdata[1]}</b><extra></extra>"
    ))

    fig.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#94A3B8")

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:11.5px; font-weight:400; color:#94A3B8;'>{subtitle}</span>",
            x=0.02, y=0.94,
            font=dict(size=13.5, color="#F8FAFC", family="Inter, sans-serif")
        ),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,19,34,0.6)",
        xaxis=dict(
            title=dict(text="LIME Feature Weight (Contribution to C2 vs Normal)", font=dict(size=11, color="#94A3B8")),
            range=x_range,
            gridcolor="#1E293B",
            zeroline=False,
            tickfont=dict(size=10, color="#94A3B8")
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=11, color="#CBD5E1"),
            gridcolor="#1E293B"
        ),
        height=390,
        margin=dict(l=10, r=45, t=65, b=40)
    )
    return fig

# ==============================================================================
# 1. STREAMLIT PAGE CONFIGURATION & METADATA
# ==============================================================================

OFFICIAL_PROJECT_TITLE = (
    "Botnet Command and Control Traffic Identification via Explainable AI "
    "for Network Anomaly Detection (SHAP/LIME-Based), "
    "Applied to Enterprise Campus Network Perimeter Defense"
)
APPLICATION_NAME = "ZERO C2"

st.set_page_config(
    page_title=f"{APPLICATION_NAME} | Enterprise Security Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 2. ENTERPRISE CYBERSECURITY DESIGN SYSTEM (CSS)
# ==============================================================================

CUSTOM_THEME_CSS = """
<style>
/* ---------------- GLOBAL PALETTE & TYPOGRAPHY ---------------- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-primary: #080D18;
    --bg-secondary: #0D192B;
    --card-bg: #14243A;
    --card-border: #1E2E48;
    --elevated-surface: #17243A;
    --elevated-border: #263C5E;
    --accent-cyan: #22D3EE;
    --accent-cyan-dim: rgba(34, 211, 238, 0.12);
    --accent-blue: #3B82F6;
    --accent-blue-dim: rgba(59, 130, 246, 0.15);
    --status-success: #10B981;
    --status-warning: #F59E0B;
    --status-danger: #EF4444;
    --text-primary: #F8FAFC;
    --text-secondary: #A5B4CC;
    --text-muted: #64748B;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ---- Eliminate the white top bar / header toolbar ---- */
header[data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
    border-bottom: 1px solid #0E1828 !important;
}
/* Toolbar icon buttons (deploy, settings, etc.) */
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] a,
header[data-testid="stHeader"] span {
    color: #64748B !important;
}
/* The Streamlit "running" spinner bar at the very top */
div[data-testid="stStatusWidget"] {
    background-color: var(--bg-primary) !important;
}
/* Eliminate any lingering white flash from the host page */
#root, .main, .stMainBlockContainer {
    background-color: var(--bg-primary) !important;
}
/* Top decoration bar — force dark so no white stripe is visible */
.stApp > header,
[data-testid="collapsedControl"],
[data-testid="stToolbar"] {
    background-color: var(--bg-primary) !important;
    border-bottom: none !important;
}
/* Wipe out the default white/light "ViewBlock" wrapper */
.stAppViewBlockContainer, .stAppViewBlock {
    background-color: var(--bg-primary) !important;
}

/* Remove default padding for immersive feel */
.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1440px !important;
}

/* ----------------------------------------------------------------
   SIDEBAR — Premium dark nav, zero default radio-button circles
   ---------------------------------------------------------------- */
section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid #172338 !important;
}

/* Hide the default "NAVIGATION" label above the radio group */
section[data-testid="stSidebar"] div.stRadio > label {
    display: none !important;
}

/* Hide the native radio circles entirely */
section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    opacity: 0 !important;
    position: absolute !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [class*="RadioGroup"] > div > label::before,
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
    display: none !important;
}

/* Each nav item wrapper */
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    display: flex !important;
    align-items: center !important;
    background: transparent !important;
    padding: 9px 12px !important;
    border-radius: 8px !important;
    margin-bottom: 3px !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
    transition: background 0.18s ease, border-color 0.18s ease !important;
    cursor: pointer !important;
    gap: 2px !important;
}

/* Unselected text */
section[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #A5B4CC !important;
    font-weight: 500 !important;
    font-size: 13.5px !important;
    margin: 0 !important;
    line-height: 1 !important;
}

/* Hover state */
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(34, 211, 238, 0.06) !important;
    border-left-color: rgba(34, 211, 238, 0.35) !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover p {
    color: #E2E8F0 !important;
}

/* Selected / active state — target both the checked input sibling and aria states */
section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
section[data-testid="stSidebar"] [data-testid="stRadio"] label[aria-checked="true"],
section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"]:checked + div,
section[data-testid="stSidebar"] [data-testid="stRadio"] input:checked ~ label {
    background: #12304A !important;
    border-left: 3px solid #22D3EE !important;
    border-color: #1A3D5C !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"] p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label[aria-checked="true"] p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* ---------------- HERO & BRAND BANNER ---------------- */
.zero-hero-container {
    background: radial-gradient(circle at 80% 20%, rgba(34, 211, 238, 0.08) 0%, rgba(13, 21, 36, 0.95) 70%), linear-gradient(135deg, #0c182c, #0e1c33 50%, #0a1424);
    border: 1px solid var(--elevated-border);
    border-radius: 16px;
    padding: 30px 34px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
}
.zero-hero-container::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent-cyan), var(--accent-blue), transparent);
}
.zero-badge-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--accent-cyan-dim);
    color: var(--accent-cyan);
    border: 1px solid rgba(34, 211, 238, 0.35);
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}
.zero-status-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
}
.zero-brand-title {
    font-size: 38px;
    font-weight: 900;
    color: #FFFFFF;
    letter-spacing: -0.5px;
    margin: 10px 0 6px 0;
    line-height: 1.15;
}
.zero-brand-title span {
    background: linear-gradient(90deg, #22D3EE, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.zero-hero-subtitle {
    font-size: 17px;
    font-weight: 600;
    color: #93C5FD;
    margin-bottom: 12px;
}
.zero-hero-desc {
    font-size: 13.5px;
    line-height: 1.65;
    color: #94A3B8;
    max-width: 720px;
}

/* ---------------- CARD & METRIC DESIGN ---------------- */
.cyber-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 20px;
    height: 100%;
    transition: transform 0.2s ease, border-color 0.2s ease;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
}
.cyber-card:hover {
    border-color: var(--elevated-border);
    transform: translateY(-2px);
}
.cyber-metric-card {
    background: linear-gradient(145deg, #101c30, #0c1626);
    border: 1px solid #1c2e4a;
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
    position: relative;
    overflow: hidden;
}
.cyber-metric-card::after {
    content: "";
    position: absolute;
    top: 0; left: 0;
    width: 3px;
    height: 100%;
    background: var(--accent-cyan);
}
.cyber-metric-card.accent-red::after { background: var(--status-danger); }
.cyber-metric-card.accent-green::after { background: var(--status-success); }
.cyber-metric-card.accent-amber::after { background: var(--status-warning); }
.cyber-metric-card.accent-blue::after { background: var(--accent-blue); }

.cyber-metric-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
    color: #889BB5;
    margin-bottom: 6px;
}
.cyber-metric-val {
    font-size: 26px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.5px;
    font-family: 'JetBrains Mono', monospace;
}
.cyber-metric-sub {
    font-size: 11.5px;
    color: #64748B;
    margin-top: 4px;
}

/* ---------------- SECTION HEADERS ---------------- */
.cyber-section-header {
    margin-top: 24px;
    margin-bottom: 14px;
}
.cyber-section-title {
    font-size: 18px;
    font-weight: 700;
    color: #F1F5F9;
    display: flex;
    align-items: center;
    gap: 8px;
}
.cyber-section-caption {
    font-size: 12.5px;
    color: #889BB5;
    margin-top: 2px;
}

/* ---------------- STREAMLIT WIDGET RESTYLING ---------------- */
div[data-testid="stMetric"] {
    background: var(--card-bg) !important;
    border: 1px solid var(--card-border) !important;
    border-radius: 10px !important;
    padding: 14px !important;
}
div[data-testid="stMetric"] label {
    color: #889BB5 !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 24px !important;
}

/* Input boxes & Selectboxes */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #0E1828 !important;
    border-color: #233754 !important;
    color: #F8FAFC !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] span {
    color: #F8FAFC !important;
}

/* Buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #0284c7, #2563eb) !important;
    border: 1px solid #38bdf8 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35) !important;
}
button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0369a1, #1d4ed8) !important;
    box-shadow: 0 4px 18px rgba(37, 99, 235, 0.55) !important;
}
button[kind="secondary"] {
    background: #111D30 !important;
    border: 1px solid #233754 !important;
    color: #E2E8F0 !important;
    border-radius: 8px !important;
}

/* Tables & DataFrames */
div[data-testid="stDataFrame"] {
    border: 1px solid var(--card-border) !important;
    border-radius: 10px !important;
    background: #0B1322 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
    border-bottom: 1px solid var(--card-border) !important;
}
.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    border: none !important;
    color: #94A3B8 !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    border-radius: 8px 8px 0 0 !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent-cyan) !important;
    border-bottom: 2px solid var(--accent-cyan) !important;
    background: rgba(34, 211, 238, 0.05) !important;
}

/* Alert callouts */
div.stAlert {
    background-color: #0E1A2C !important;
    border: 1px solid #1E3452 !important;
    border-radius: 10px !important;
    color: #E2E8F0 !important;
}
</style>
"""

st.markdown(CUSTOM_THEME_CSS, unsafe_allow_html=True)

# ==============================================================================
# 3. CACHED DATA & MODEL LOADERS
# ==============================================================================

FEATURES = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

@st.cache_data(show_spinner=False)
def load_dataset():
    """Load and validate the CTU-13 Scenario 9 sample dataset."""
    df = pd.read_csv("data/ctu13_scenario9_sample.csv")
    return df

@st.cache_resource(show_spinner=False)
def load_all_models():
    """Load baseline Logistic Regression, optimized Logistic Regression, and deduplicated XGBoost models."""
    lr_base = joblib.load("results/logistic_model.joblib")
    lr_opt = joblib.load("results/logistic_model_classweight_10.joblib")
    xgb = joblib.load("results/xgboost_deduplicated_model.joblib")
    return {
        "lr_baseline": lr_base,
        "lr_optimized": lr_opt,
        "xgboost": xgb
    }

@st.cache_data(show_spinner=False)
def compute_all_evaluations():
    """
    Compute rigorous evaluation metrics and curves once and cache them.
    Guarantees lightning-fast page navigation and exact fidelity.
    """
    df = load_dataset()
    models = load_all_models()

    X = df[FEATURES]
    y = df["Target"].astype(int)

    # 1. Standard stratified split for Logistic Regression models
    X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline Logistic Regression (Threshold 0.50)
    p_base = models["lr_baseline"].predict_proba(X_test_lr)[:, 1]
    pred_base = (p_base >= 0.50).astype(int)
    cm_base = confusion_matrix(y_test_lr, pred_base)
    fpr_base, tpr_base, _ = roc_curve(y_test_lr, p_base)
    prec_c_base, rec_c_base, _ = precision_recall_curve(y_test_lr, p_base)

    eval_base = {
        "accuracy": accuracy_score(y_test_lr, pred_base),
        "precision": precision_score(y_test_lr, pred_base, zero_division=0),
        "recall": recall_score(y_test_lr, pred_base, zero_division=0),
        "f1": f1_score(y_test_lr, pred_base, zero_division=0),
        "roc_auc": roc_auc_score(y_test_lr, p_base),
        "pr_auc": average_precision_score(y_test_lr, p_base),
        "cm": cm_base,
        "fp": int(cm_base[0, 1]),
        "fn": int(cm_base[1, 0]),
        "tp": int(cm_base[1, 1]),
        "tn": int(cm_base[0, 0]),
        "fpr": fpr_base,
        "tpr": tpr_base,
        "precision_curve": prec_c_base,
        "recall_curve": rec_c_base,
        "report": classification_report(y_test_lr, pred_base, target_names=["Normal", "C&C"], output_dict=True, zero_division=0),
        "probabilities": p_base,
        "predictions": pred_base,
        "y_test": y_test_lr,
        "X_test": X_test_lr,
        "X_train": X_train_lr,
        "threshold": 0.50
    }

    # Optimized Logistic Regression (Threshold 0.80)
    p_opt = models["lr_optimized"].predict_proba(X_test_lr)[:, 1]
    pred_opt = (p_opt >= 0.80).astype(int)
    cm_opt = confusion_matrix(y_test_lr, pred_opt)
    fpr_opt, tpr_opt, _ = roc_curve(y_test_lr, p_opt)
    prec_c_opt, rec_c_opt, _ = precision_recall_curve(y_test_lr, p_opt)

    eval_opt = {
        "accuracy": accuracy_score(y_test_lr, pred_opt),
        "precision": precision_score(y_test_lr, pred_opt, zero_division=0),
        "recall": recall_score(y_test_lr, pred_opt, zero_division=0),
        "f1": f1_score(y_test_lr, pred_opt, zero_division=0),
        "roc_auc": roc_auc_score(y_test_lr, p_opt),
        "pr_auc": average_precision_score(y_test_lr, p_opt),
        "cm": cm_opt,
        "fp": int(cm_opt[0, 1]),
        "fn": int(cm_opt[1, 0]),
        "tp": int(cm_opt[1, 1]),
        "tn": int(cm_opt[0, 0]),
        "fpr": fpr_opt,
        "tpr": tpr_opt,
        "precision_curve": prec_c_opt,
        "recall_curve": rec_c_opt,
        "report": classification_report(y_test_lr, pred_opt, target_names=["Normal", "C&C"], output_dict=True, zero_division=0),
        "probabilities": p_opt,
        "predictions": pred_opt,
        "y_test": y_test_lr,
        "X_test": X_test_lr,
        "X_train": X_train_lr,
        "threshold": 0.80
    }

    # 2. Deduplicated XGBoost evaluated on the SAME test split as Logistic Regression models
    # NOTE: The XGBoost model was trained on a deduplicated training set, but for fair comparison
    # we evaluate it on the identical test records used by the LR models (X_test_lr, y_test_lr).
    p_xgb = models["xgboost"].predict_proba(X_test_lr)[:, 1]
    pred_xgb = (p_xgb >= 0.50).astype(int)
    cm_xgb = confusion_matrix(y_test_lr, pred_xgb)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test_lr, p_xgb)
    prec_c_xgb, rec_c_xgb, _ = precision_recall_curve(y_test_lr, p_xgb)

    eval_xgb = {
        "accuracy": accuracy_score(y_test_lr, pred_xgb),
        "precision": precision_score(y_test_lr, pred_xgb, zero_division=0),
        "recall": recall_score(y_test_lr, pred_xgb, zero_division=0),
        "f1": f1_score(y_test_lr, pred_xgb, zero_division=0),
        "roc_auc": roc_auc_score(y_test_lr, p_xgb),
        "pr_auc": average_precision_score(y_test_lr, p_xgb),
        "cm": cm_xgb,
        "fp": int(cm_xgb[0, 1]),
        "fn": int(cm_xgb[1, 0]),
        "tp": int(cm_xgb[1, 1]),
        "tn": int(cm_xgb[0, 0]),
        "fpr": fpr_xgb,
        "tpr": tpr_xgb,
        "precision_curve": prec_c_xgb,
        "recall_curve": rec_c_xgb,
        "report": classification_report(y_test_lr, pred_xgb, target_names=["Normal", "C&C"], output_dict=True, zero_division=0),
        "probabilities": p_xgb,
        "predictions": pred_xgb,
        "y_test": y_test_lr,
        "X_test": X_test_lr,
        "X_train": X_train_lr,
        "threshold": 0.50
    }

    return {
        "baseline_lr": eval_base,
        "optimized_lr": eval_opt,
        "xgboost": eval_xgb
    }

@st.cache_data(show_spinner=False)
def load_precomputed_artifacts():
    """Load research result files for fast instant rendering on XAI and Consistency pages."""
    artifacts = {}

    csv_paths = {
        "xgb_shap_importance": "results/xgboost_shap_importance.csv",
        "xgb_lime_importance": "results/xgboost_lime_importance.csv",
        "xgb_shap_lime_comp": "results/xgboost_shap_lime_comparison.csv",
        "xgb_lime_stability": "results/xgboost_lime_stability.csv",
        "xgb_shap_stability": "results/xgboost_shap_stability.csv",
        "multiseed_lime_summary": "results/multiseed_lime_summary.csv",
        "multiseed_shap_summary": "results/multiseed_shap_summary.csv",
        "model_fp_comparison": "results/model_fp_comparison.csv",
        "xgb_lime_individual_by_rec": "results/xgboost_lime_individual_stability_by_record.csv"
    }

    for key, path in csv_paths.items():
        if os.path.exists(path):
            try:
                artifacts[key] = pd.read_csv(path)
            except Exception:
                artifacts[key] = None
        else:
            artifacts[key] = None

    text_paths = {
        "multiseed_summary": "results/multiseed_experiment_summary.txt",
        "xgb_lime_individual_summary": "results/xgboost_lime_individual_stability_summary.txt",
        "shap_port_summary": "results/shap_port_conditions_summary.txt",
        "lime_port_summary": "results/lime_port_conditions_summary.txt",
        "shap_consistency_summary": "results/shap_consistency_summary.txt",
        "lime_consistency_summary": "results/lime_consistency_summary.txt"
    }

    for key, path in text_paths.items():
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    artifacts[key] = f.read().strip()
            except Exception:
                artifacts[key] = None
        else:
            artifacts[key] = None

    return artifacts

# ==============================================================================
# 4. INITIALIZE DATA & EVALUATION ENGINE
# ==============================================================================

raw_df = load_dataset()
loaded_models = load_all_models()
eval_data = compute_all_evaluations()
artifacts = load_precomputed_artifacts()

# ==============================================================================
# 5. SIDEBAR NAVIGATION & TELEMETRY
# ==============================================================================

with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 4px 16px 4px;">
        <div style="display:flex; align-items:center; gap:10px;">
            <div style="background:linear-gradient(135deg, #0284c7, #2563eb); width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center; box-shadow:0 0 15px rgba(34,211,238,0.4);">
                <span style="font-size:20px;">🛡️</span>
            </div>
            <div>
                <div style="font-size:18px; font-weight:900; letter-spacing:1px; color:#FFFFFF; line-height:1;">ZERO <span style="color:#22D3EE;">C2</span></div>
                <div style="font-size:10px; font-weight:700; color:#60A5FA; letter-spacing:1.5px; text-transform:uppercase; margin-top:2px;">Security Analytics</div>
            </div>
        </div>
        <div style="margin-top:14px; background:#0B1424; border:1px solid #1E2E48; padding:8px 12px; border-radius:8px;">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <span style="font-size:11px; font-weight:600; color:#94A3B8;">PERIMETER STATUS</span>
                <span style="display:inline-block; width:7px; height:7px; background:#10B981; border-radius:50%; box-shadow:0 0 8px #10B981;"></span>
            </div>
            <div style="font-size:12px; font-weight:700; color:#34D399; margin-top:2px;">PROTECTION ACTIVE</div>
            <div style="font-size:10px; color:#64748B; margin-top:1px;">CTU-13 Scenario 9 NetFlow</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Initialize session state for page navigation if not present
    if "selected_page" not in st.session_state:
        st.session_state.selected_page = "Home"

    nav_pages = {
        "Home": "🏠",
        "Dashboard": "📊",
        "Analyze Traffic": "📡",
        "Security Alerts": "🚨",
        "Model Performance": "📈",
        "Explainable AI": "🔍",
        "SHAP-LIME Consistency": "⚖️",
        "Traffic Analysis": "🌐",
        "How It Works": "📘"
    }

    st.markdown("""
    <style>
    /* Custom Sidebar Nav Button Styling */
    section[data-testid="stSidebar"] .stButton > button {
        width: 100% !important;
        text-align: left !important;
        border-radius: 8px !important;
        padding: 9px 14px !important;
        font-weight: 500 !important;
        font-size: 13.5px !important;
        transition: all 0.18s ease !important;
        border: 1px solid transparent !important;
        justify-content: flex-start !important;
    }
    /* Unselected navigation button style */
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        color: #A5B4CC !important;
        border: 1px solid transparent !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: rgba(34, 211, 238, 0.08) !important;
        color: #E2E8F0 !important;
        border-color: rgba(34, 211, 238, 0.25) !important;
    }
    /* Selected active navigation button style */
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #12304A !important;
        color: #FFFFFF !important;
        border-left: 3px solid #22D3EE !important;
        border-top: 1px solid #1A3D5C !important;
        border-right: 1px solid #1A3D5C !important;
        border-bottom: 1px solid #1A3D5C !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background-color: #163A5E !important;
        color: #FFFFFF !important;
        border-left: 3px solid #22D3EE !important;
    }

    /* ---------------- GLOBAL WIDGET & TABLE DARK REFINEMENTS ---------------- */
    /* File uploader dark styling */
    [data-testid="stFileUploader"] {
        background-color: var(--card-bg) !important;
        border: 1px dashed var(--card-border) !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #0D1626 !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 10px !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #1D3456 !important;
        color: #22D3EE !important;
        border: 1px solid #2B4C7E !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] button:hover {
        background-color: #25426E !important;
        border-color: #22D3EE !important;
    }

    /* Dataframe & Table dark theme overrides */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background-color: var(--card-bg) !important;
        border: 1px solid var(--card-border) !important;
        border-radius: 12px !important;
    }
    /* Target internal table elements if any */
    .stDataFrame tr:nth-child(even) {
        background-color: #0E172A !important;
    }
    .stDataFrame tr:nth-child(odd) {
        background-color: #14243A !important;
    }
    .stDataFrame th {
        background-color: #1A2E4C !important;
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    /* Slider track & thumb cyan enhancement */
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background-color: #22D3EE !important;
        box-shadow: 0 0 10px rgba(34, 211, 238, 0.5) !important;
    }
    .stSlider [data-baseweb="slider"] div[class*="track"] {
        background-color: #22D3EE !important;
    }

    /* Selectbox & input dropdown dark styling */
    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background-color: #0D192B !important;
        border: 1px solid var(--card-border) !important;
        color: #F8FAFC !important;
        border-radius: 8px !important;
    }
    </style>
    """, unsafe_allow_html=True)

    for page_name, icon in nav_pages.items():
        is_selected = (st.session_state.selected_page == page_name)
        if is_selected:
            # Active selected state: full-width dark blue background #12304A, 3px cyan left border #22D3EE, white bold text
            btn_label = f"{icon}  **{page_name}**"
            btn_type = "primary"
        else:
            # Unselected state: transparent background, muted blue-grey text #A5B4CC
            btn_label = f"{icon}  {page_name}"
            btn_type = "secondary"

        if st.button(btn_label, key=f"nav_btn_{page_name}", type=btn_type):
            st.session_state.selected_page = page_name
            st.rerun()

    selected_page = st.session_state.selected_page

    st.markdown("---")

    st.markdown("""
    <div style="padding: 2px 4px;">
        <div style="font-size:11px; font-weight:700; color:#889BB5; letter-spacing:1px; text-transform:uppercase; margin-bottom:8px;">Active ML Pipelines</div>
        <div style="background:#0D1728; border:1px solid #1C2D47; border-radius:8px; padding:10px; margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:12px; font-weight:600; color:#E2E8F0;">XGBoost (Hist)</span>
                <span style="font-size:10px; background:rgba(34,211,238,0.15); color:#22D3EE; padding:2px 6px; border-radius:4px; font-weight:700;">ACC: 99.79%</span>
            </div>
            <div style="font-size:11px; color:#64748B; margin-top:3px;">TreeExplainer XAI Engine</div>
        </div>
        <div style="background:#0D1728; border:1px solid #1C2D47; border-radius:8px; padding:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:12px; font-weight:600; color:#E2E8F0;">Logistic Reg (Opt)</span>
                <span style="font-size:10px; background:rgba(59,130,246,0.15); color:#60A5FA; padding:2px 6px; border-radius:4px; font-weight:700;">FP -27.2%</span>
            </div>
            <div style="font-size:11px; color:#64748B; margin-top:3px;">LinearExplainer + LIME</div>
        </div>
        <div style="margin-top:14px; font-size:10.5px; color:#64748B; line-height:1.4;">
            Research prototype evaluated on CTU-13 Scenario 9 offline NetFlow capture.
        </div>
    </div>
    """, unsafe_allow_html=True)

# Helper function to plot clean confusion matrices
def create_styled_confusion_matrix(cm, title):
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Normal (0)", "C&C (1)"],
        y=["Normal (0)", "C&C (1)"],
        labels={"x": "Predicted Class", "y": "Ground Truth", "color": "Flows"},
        color_continuous_scale=[[0, "#0D1829"], [0.5, "#1E3A8A"], [1.0, "#22D3EE"]]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=35, b=20, l=20, r=20),
        height=320,
        title=dict(text=title, font=dict(size=14, color="#E2E8F0")),
        font=dict(family="Inter, sans-serif", color="#94A3B8")
    )
    return fig

# ==============================================================================
# PAGE 1: HOME (IMPRESSIVE ENTERPRISE HERO & PILLARS)
# ==============================================================================

if selected_page == "Home":

    # --- HERO SECTION ---
    hero_col1, hero_col2 = st.columns([1.65, 1.0])

    with hero_col1:
        st.markdown(f"""
        <div class="zero-hero-container">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
                <span class="zero-badge-pill">Enterprise Perimeter Defense</span>
                <span class="zero-status-live">● SYSTEM OPERATIONAL</span>
            </div>
            <div class="zero-brand-title">ZERO <span>C2</span></div>
            <div class="zero-hero-subtitle">Explainable AI-Powered Botnet Command &amp; Control Detection</div>
            <div class="zero-hero-desc">
                Detect suspicious network communication, investigate potential command-and-control activity,
                and understand every machine learning prediction through model-agnostic Explainable AI (SHAP &amp; LIME).
                Tailored for enterprise campus perimeter anomaly detection.
            </div>
            <div style="margin-top:22px; display:flex; gap:12px; align-items:center;">
                <div style="background:#0F243E; border:1px solid #254F7E; padding:8px 14px; border-radius:8px; font-size:12px; font-weight:600; color:#E0F2FE;">
                    🎯 Target Dataset: <span style="color:#38BDF8;">CTU-13 Scenario 9 NetFlow</span>
                </div>
                <div style="background:#0F243E; border:1px solid #254F7E; padding:8px 14px; border-radius:8px; font-size:12px; font-weight:600; color:#E0F2FE;">
                    🔍 XAI Algorithms: <span style="color:#38BDF8;">TreeSHAP &amp; LIME</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with hero_col2:
        st.markdown("""
        <div class="zero-hero-container" style="text-align:center; display:flex; flex-direction:column; justify-content:center; align-items:center;">
            <svg viewBox="0 0 320 220" width="90%" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <radialGradient id="cyberGlow" cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stop-color="#22D3EE" stop-opacity="0.3"/>
                        <stop offset="100%" stop-color="#080D18" stop-opacity="0"/>
                    </radialGradient>
                    <linearGradient id="shieldGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#22D3EE"/>
                        <stop offset="50%" stop-color="#3B82F6"/>
                        <stop offset="100%" stop-color="#1E3A8A"/>
                    </linearGradient>
                </defs>
                <circle cx="160" cy="110" r="95" fill="url(#cyberGlow)"/>
                <circle cx="160" cy="110" r="85" fill="none" stroke="#22D3EE" stroke-opacity="0.25" stroke-dasharray="4 4"/>
                <ellipse cx="160" cy="110" rx="90" ry="32" fill="none" stroke="#3B82F6" stroke-opacity="0.35"/>
                <ellipse cx="160" cy="110" rx="35" ry="90" fill="none" stroke="#22D3EE" stroke-opacity="0.35"/>
                <!-- Radar grid nodes -->
                <circle cx="90" cy="80" r="3.5" fill="#22D3EE"/>
                <circle cx="230" cy="80" r="3.5" fill="#3B82F6"/>
                <circle cx="85" cy="140" r="3.5" fill="#3B82F6"/>
                <circle cx="235" cy="140" r="3.5" fill="#22D3EE"/>
                <line x1="90" y1="80" x2="230" y2="80" stroke="#22D3EE" stroke-opacity="0.2"/>
                <line x1="85" y1="140" x2="235" y2="140" stroke="#3B82F6" stroke-opacity="0.2"/>
                <!-- Central Shield -->
                <path d="M160 55 L205 75 V115 C205 145 185 165 160 178 C135 165 115 145 115 115 V75 Z" fill="url(#shieldGrad)" stroke="#E0F2FE" stroke-width="2"/>
                <path d="M160 70 L192 85 V115 C192 136 177 151 160 160 C143 151 128 136 128 115 V85 Z" fill="#0A1526" stroke="#38BDF8" stroke-width="1.5"/>
                <!-- Lock Icon inside shield -->
                <rect x="148" y="105" width="24" height="20" rx="4" fill="#22D3EE"/>
                <path d="M153 105 V99 A7 7 0 0 1 167 99 V105" fill="none" stroke="#E0F2FE" stroke-width="3"/>
                <circle cx="160" cy="113" r="2.5" fill="#0A1526"/>
                <path d="M160 115 V120" stroke="#0A1526" stroke-width="2"/>
            </svg>
            <div style="font-size:13px; font-weight:700; color:#E0F2FE; margin-top:6px;">PERIMETER THREAT TELEMETRY</div>
            <div style="font-size:11px; color:#34D399;">● REAL-TIME BEACON DETECTION SIMULATOR</div>
        </div>
        """, unsafe_allow_html=True)

    # --- THREE CORE ARCHITECTURAL PILLARS ---
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🛡️ Core System Architecture Pillars</div>
        <div class="cyber-section-caption">Three integrated layers delivering accurate detection and transparent decision justification.</div>
    </div>
    """, unsafe_allow_html=True)

    p1, p2, p3 = st.columns(3)

    with p1:
        st.markdown("""
        <div class="cyber-card">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
                <span style="font-size:24px;">📡</span>
                <div>
                    <div style="font-size:15px; font-weight:700; color:#F8FAFC;">1. Intelligent Threat Detection</div>
                    <div style="font-size:11px; color:#38BDF8; font-weight:600;">High-Precision Machine Learning</div>
                </div>
            </div>
            <p style="font-size:12.5px; color:#94A3B8; line-height:1.6; margin:0;">
                Leverages advanced tree-based gradient boosting (XGBoost) and regularized logistic classification
                to isolate stealthy Command and Control communication channels, beaconing loops, and periodic IRC/HTTP heartbeats from millions of benign network flows.
            </p>
            <div style="margin-top:14px; font-size:11px; color:#60A5FA; font-weight:600;">
                • 11 Flow Attributes • Deduplication Filtering • 99.79% Test Accuracy
            </div>
        </div>
        """, unsafe_allow_html=True)

    with p2:
        st.markdown("""
        <div class="cyber-card">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
                <span style="font-size:24px;">🔍</span>
                <div>
                    <div style="font-size:15px; font-weight:700; color:#F8FAFC;">2. Explainable AI Investigation</div>
                    <div style="font-size:11px; color:#22D3EE; font-weight:600;">SHAP &amp; LIME Dual Attribution</div>
                </div>
            </div>
            <p style="font-size:12.5px; color:#94A3B8; line-height:1.6; margin:0;">
                Transforms black-box detections into actionable security intelligence. Uses Shapley Additive exPlanations
                (TreeSHAP &amp; LinearSHAP) and Local Interpretable Model-agnostic Explanations (LIME) to reveal exactly which packet sizes, byte ratios, and ports triggered alerts.
            </p>
            <div style="margin-top:14px; font-size:11px; color:#22D3EE; font-weight:600;">
                • Local Attributions • Feature Stability Analysis • Analyst Justifications
            </div>
        </div>
        """, unsafe_allow_html=True)

    with p3:
        st.markdown("""
        <div class="cyber-card">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:12px;">
                <span style="font-size:24px;">📊</span>
                <div>
                    <div style="font-size:15px; font-weight:700; color:#F8FAFC;">3. SOC Security Analytics</div>
                    <div style="font-size:11px; color:#10B981; font-weight:600;">Perimeter Triage &amp; Benchmarks</div>
                </div>
            </div>
            <p style="font-size:12.5px; color:#94A3B8; line-height:1.6; margin:0;">
                Empowers SOC analysts with interactive alert triage, False Positive reduction experiments (-27.2% FP tuning),
                destination port condition diagnostics (Port 80 vs. custom IRC ports), and on-demand NetFlow CSV analysis.
            </p>
            <div style="margin-top:14px; font-size:11px; color:#34D399; font-weight:600;">
                • False Positive Optimization • Port Breakdown • CSV &amp; Manual Triage
            </div>
        </div>
        """, unsafe_allow_html=True)

    # --- SIX KEY CAPABILITIES GRID ---
    st.markdown("""
    <div class="cyber-section-header" style="margin-top:30px;">
        <div class="cyber-section-title">⚡ Platform Capabilities</div>
        <div class="cyber-section-caption">Core analytical modules designed for security research and operational triage.</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)

    capabilities = [
        ("🤖 Machine Learning Detection", "XGBoost and tuned Logistic Regression models optimized for extreme class-imbalanced NetFlow classification.", c1),
        ("🌳 SHAP Explainability", "Global feature impact ranking and individual flow waterfall plots detailing positive and negative C2 risk drivers.", c2),
        ("🍋 LIME Interpretability", "Local surrogate perturbation modeling for verifying local decision boundaries on individual suspect flows.", c3),
        ("🚨 Alert Triage & Inspection", "Interactive incident review table with risk probabilities, flow telemetry, and exportable CSV reports.", c4),
        ("📈 3-Model Benchmarking", "Direct side-by-side comparison of Baseline LR, Optimized LR, and XGBoost with ROC, PR, and Confusion Matrices.", c5),
        ("⚖️ XAI Consistency Research", "Empirical evaluation of Jaccard similarity, multi-seed robustness, and the measurable disagreement between SHAP & LIME.", c6)
    ]

    for title, desc, col in capabilities:
        with col:
            st.markdown(f"""
            <div class="cyber-metric-card" style="margin-bottom:14px;">
                <div style="font-size:14px; font-weight:700; color:#E2E8F0; margin-bottom:6px;">{title}</div>
                <div style="font-size:12px; color:#889BB5; line-height:1.5;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

# ==============================================================================
# PAGE 2: DASHBOARD (HIGH-QUALITY SOC OVERVIEW)
# ==============================================================================

elif selected_page == "Dashboard":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">🛡️ Security Operations Center (SOC) Overview</div>
        <div class="cyber-section-caption">Dataset Traffic Telemetry | CTU-13 Scenario 9 NetFlow Analysis | Real ML Model Outputs</div>
    </div>
    """, unsafe_allow_html=True)

    total_flows = len(raw_df)
    c2_count = int(raw_df["Target"].sum())
    normal_count = total_flows - c2_count
    c2_percentage = (c2_count / total_flows) * 100

    # Top KPI Row
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"""
        <div class="cyber-metric-card accent-blue">
            <div class="cyber-metric-title">TOTAL ANALYZED FLOWS</div>
            <div class="cyber-metric-val">{total_flows:,}</div>
            <div class="cyber-metric-sub">Sampled CTU-13 dataset</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="cyber-metric-card accent-green">
            <div class="cyber-metric-title">BENIGN FLOWS</div>
            <div class="cyber-metric-val">{normal_count:,}</div>
            <div class="cyber-metric-sub">{normal_count/total_flows*100:.1f}% normal traffic</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="cyber-metric-card accent-red">
            <div class="cyber-metric-title">DETECTED C2 FLOWS</div>
            <div class="cyber-metric-val">{c2_count:,}</div>
            <div class="cyber-metric-sub">{c2_percentage:.2f}% infection rate</div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="cyber-metric-card accent-cyan">
            <div class="cyber-metric-title">XGBOOST TEST ACCURACY</div>
            <div class="cyber-metric-val">{eval_data['xgboost']['accuracy']*100:.2f}%</div>
            <div class="cyber-metric-sub">ROC-AUC: {eval_data['xgboost']['roc_auc']:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

    with m5:
        st.markdown(f"""
        <div class="cyber-metric-card accent-amber">
            <div class="cyber-metric-title">LOGISTIC RECALL (BASE)</div>
            <div class="cyber-metric-val">{eval_data['baseline_lr']['recall']*100:.2f}%</div>
            <div class="cyber-metric-sub">High-recall screening</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    c_left, c_right = st.columns([1, 1.2])

    with c_left:
        st.markdown("""
        <div class="cyber-card">
            <div style="font-size:14px; font-weight:700; color:#E2E8F0; margin-bottom:4px;">Flow Distribution (Normal vs. C2)</div>
            <div style="font-size:11.5px; color:#889BB5; margin-bottom:10px;">Classification composition of monitored perimeter records</div>
        </div>
        """, unsafe_allow_html=True)

        dist_df = pd.DataFrame({
            "Traffic Class": ["Normal / Benign", "Botnet C&C Activity"],
            "Flows": [normal_count, c2_count]
        })
        fig_donut = px.pie(
            dist_df,
            names="Traffic Class",
            values="Flows",
            hole=0.65,
            color="Traffic Class",
            color_discrete_map={
                "Normal / Benign": "#3B82F6",
                "Botnet C&C Activity": "#EF4444"
            }
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label", pull=[0, 0.05])
        fig_donut.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=10, l=10, r=10),
            height=280,
            showlegend=False,
            font=dict(family="Inter, sans-serif", color="#94A3B8")
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

    with c_right:
        st.markdown("""
        <div class="cyber-card">
            <div style="font-size:14px; font-weight:700; color:#E2E8F0; margin-bottom:4px;">Top Protocols & C2 Proportion</div>
            <div style="font-size:11.5px; color:#889BB5; margin-bottom:10px;">Distribution across network layer protocols</div>
        </div>
        """, unsafe_allow_html=True)

        proto_grouped = raw_df.groupby(["Proto", "Target"]).size().unstack(fill_value=0).reset_index()
        proto_grouped.columns = ["Proto", "Normal", "C2"]
        proto_grouped["Total"] = proto_grouped["Normal"] + proto_grouped["C2"]
        proto_grouped = proto_grouped.sort_values("Total", ascending=False).head(5)

        fig_proto = go.Figure()
        fig_proto.add_trace(go.Bar(
            name="Normal Traffic",
            x=proto_grouped["Proto"],
            y=proto_grouped["Normal"],
            marker_color="#3B82F6"
        ))
        fig_proto.add_trace(go.Bar(
            name="Botnet C2",
            x=proto_grouped["Proto"],
            y=proto_grouped["C2"],
            marker_color="#EF4444"
        ))
        fig_proto.update_layout(
            barmode="stack",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=15, b=20, l=10, r=10),
            height=280,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            font=dict(family="Inter, sans-serif", color="#94A3B8")
        )
        st.plotly_chart(fig_proto, use_container_width=True, config={"displayModeBar": False})

    # Destination Port Intelligence Row
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🌐 Key Destination Port Analysis (C2 Infiltration Channels)</div>
        <div class="cyber-section-caption">Identifying ports most frequently exploited for malicious beaconing and commands.</div>
    </div>
    """, unsafe_allow_html=True)

    c2_ports = raw_df[raw_df["Target"] == 1]["Dport"].astype(str).value_counts().head(8).reset_index()
    c2_ports.columns = ["Destination Port", "C2 Flows"]

    fig_ports = px.bar(
        c2_ports,
        x="Destination Port",
        y="C2 Flows",
        color="C2 Flows",
        color_continuous_scale=[[0, "#1E3A8A"], [1, "#22D3EE"]],
        text="C2 Flows"
    )
    fig_ports.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20, b=20, l=10, r=10),
        height=260,
        coloraxis_showscale=False,
        font=dict(family="Inter, sans-serif", color="#94A3B8")
    )
    fig_ports.update_traces(textposition="outside")
    st.plotly_chart(fig_ports, use_container_width=True, config={"displayModeBar": False})

    # Recent Alerts Preview Table
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🚨 Recent High-Priority C2 Threat Detections</div>
        <div class="cyber-section-caption">Sample from held-out test evaluation categorized by model confidence.</div>
    </div>
    """, unsafe_allow_html=True)

    test_xgb = eval_data["xgboost"]["X_test"].copy()
    test_xgb["Actual Class"] = eval_data["xgboost"]["y_test"].values
    test_xgb["Confidence"] = eval_data["xgboost"]["probabilities"]
    test_xgb["Prediction"] = eval_data["xgboost"]["predictions"]

    alerts_preview = test_xgb[test_xgb["Prediction"] == 1].sort_values("Confidence", ascending=False).head(8)
    alerts_preview["Status"] = "MALICIOUS C2"
    alerts_preview["Confidence"] = alerts_preview["Confidence"].apply(lambda p: f"{p*100:.2f}%")
    alerts_preview["Actual"] = alerts_preview["Actual Class"].map({0: "Normal", 1: "C&C"})

    display_cols = ["Status", "Confidence", "Actual", "Proto", "Sport", "Dport", "Dir", "TotPkts", "TotBytes", "Dur"]
    st.dataframe(alerts_preview[display_cols].reset_index(drop=True), use_container_width=True)

# ==============================================================================
# PAGE 3: ANALYZE TRAFFIC (BATCH CSV UPLOAD + INTERACTIVE MANUAL FLOW INSPECTOR)
# ==============================================================================

elif selected_page == "Analyze Traffic":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">📡 Network Traffic Analysis Workspace</div>
        <div class="cyber-section-caption">Batch process external NetFlow captures or inspect individual suspect flows in real time.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_upload, tab_manual = st.tabs(["📁 Batch NetFlow CSV Upload", "🧪 Interactive Manual Flow Inspector"])

    # ---------------- TAB 1: BATCH CSV UPLOAD ----------------
    with tab_upload:
        st.write("Upload an enterprise NetFlow export to classify traffic using the trained preprocessors and classifiers.")

        col_cfg1, col_cfg2 = st.columns([1, 1])
        with col_cfg1:
            chosen_model_name = st.selectbox(
                "Select Active Detection Model",
                ["Deduplicated XGBoost (Hist) [Recommended]", "Optimized Logistic Regression (FP Reduced)"],
                index=0
            )
        with col_cfg2:
            custom_thresh = st.slider(
                "Classification Decision Threshold",
                min_value=0.10, max_value=0.99,
                value=0.50 if "XGBoost" in chosen_model_name else 0.80,
                step=0.05,
                help="Adjust sensitivity: lower threshold captures more threats (higher recall); higher threshold reduces false alerts."
            )

        uploaded_csv = st.file_uploader(
            "Upload NetFlow CSV (requires columns: Dur, Proto, Sport, Dir, Dport, State, sTos, dTos, TotPkts, TotBytes, SrcBytes)",
            type=["csv"]
        )

        if uploaded_csv is not None:
            try:
                up_df = pd.read_csv(uploaded_csv)
                # Normalize column headers (strip whitespace and handle casing)
                column_mapping = {col: col.strip() for col in up_df.columns}
                up_df.rename(columns=column_mapping, inplace=True)

                missing_cols = [c for c in FEATURES if c not in up_df.columns]

                if missing_cols:
                    st.error(f"❌ Uploaded file is missing required feature columns: {', '.join(missing_cols)}")
                else:
                    st.success(f"✓ Valid NetFlow schema verified: {len(up_df):,} records ready for analysis.")
                    st.dataframe(up_df.head(5), use_container_width=True)

                    if st.button("🚀 Execute Security Analysis", type="primary"):
                        with st.spinner("Executing pipeline preprocessing and generating threat probabilities..."):
                            active_model = loaded_models["xgboost"] if "XGBoost" in chosen_model_name else loaded_models["lr_optimized"]
                            features_data = up_df[FEATURES].copy()

                            probs = active_model.predict_proba(features_data)[:, 1]
                            preds = (probs >= custom_thresh).astype(int)

                            results_df = up_df.copy()
                            results_df["C2_Risk_Score"] = np.round(probs, 4)
                            results_df["Confidence_Pct"] = (probs * 100).round(2).astype(str) + "%"
                            results_df["Detection"] = np.where(preds == 1, "BOTNET C&C DETECTED", "BENIGN / NORMAL")

                            c2_flagged = int((preds == 1).sum())
                            normal_flagged = len(up_df) - c2_flagged

                            st.markdown("---")
                            st.subheader("Analysis Summary")

                            k1, k2, k3, k4 = st.columns(4)
                            k1.metric("Analyzed Flows", f"{len(up_df):,}")
                            k2.metric("Benign Flows", f"{normal_flagged:,}")
                            k3.metric("Malicious Flows Flagged", f"{c2_flagged:,}", delta=f"{c2_flagged/len(up_df)*100:.1f}%")
                            k4.metric("Model Threshold", f"{custom_thresh:.2f}")

                            # Show results preview with styling
                            st.markdown("#### Classified Flows (Ranked by Risk)")
                            st.dataframe(
                                results_df.sort_values("C2_Risk_Score", ascending=False).reset_index(drop=True),
                                use_container_width=True
                            )

                            # CSV Export
                            csv_data = results_df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Export Classified Results (CSV)",
                                data=csv_data,
                                file_name="zero_c2_traffic_analysis.csv",
                                mime="text/csv"
                            )
            except Exception as e:
                st.error(f"Error processing uploaded CSV: {str(e)}")
        else:
            # Provide sample CSV download helper
            st.info("💡 Don't have a NetFlow file ready? You can download a 20-record sample from CTU-13 Scenario 9 below to test the workspace.")
            sample_for_user = raw_df[FEATURES].head(25)
            sample_bytes = sample_for_user.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Test NetFlow Sample CSV",
                data=sample_bytes,
                file_name="ctu13_scenario9_sample_test.csv",
                mime="text/csv"
            )

    # ---------------- TAB 2: MANUAL FLOW INSPECTOR ----------------
    with tab_manual:
        st.write("Construct a single network flow to simulate perimeter sensor input and view real-time model scoring.")

        with st.form("manual_flow_form"):
            r1c1, r1c2, r1c3, r1c4 = st.columns(4)
            with r1c1:
                in_proto = st.selectbox("Protocol (Proto)", ["tcp", "udp", "icmp"], index=0)
            with r1c2:
                in_dir = st.selectbox("Direction (Dir)", ["  <->", "   ->", "  <-", "  <?>"], index=1)
            with r1c3:
                in_dport = st.selectbox("Destination Port (Dport)", ["80", "443", "6667", "888", "53", "13363", "22", "8080"], index=2)
            with r1c4:
                in_sport = st.text_input("Source Port (Sport)", value="12114")

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            with r2c1:
                in_state = st.selectbox("Connection State (State)", ["CON", "FSA_FSA", "FSPA_FSPA", "SRPA_SPA", "S_RA", "INT", "PA_PA"], index=1)
            with r2c2:
                in_dur = st.number_input("Flow Duration (Dur seconds)", min_value=0.0, max_value=4000.0, value=0.005, step=0.01)
            with r2c3:
                in_pkts = st.number_input("Total Packets (TotPkts)", min_value=1, max_value=100000, value=4, step=1)
            with r2c4:
                in_bytes = st.number_input("Total Bytes (TotBytes)", min_value=1, max_value=50000000, value=256, step=10)

            r3c1, r3c2, r3c3, r3c4 = st.columns(4)
            with r3c1:
                in_srcbytes = st.number_input("Source Bytes (SrcBytes)", min_value=0, max_value=50000000, value=128, step=10)
            with r3c2:
                in_stos = st.number_input("Source TOS (sTos)", min_value=0.0, max_value=255.0, value=0.0, step=1.0)
            with r3c3:
                in_dtos = st.number_input("Destination TOS (dTos)", min_value=0.0, max_value=255.0, value=0.0, step=1.0)
            with r3c4:
                in_eval_model = st.selectbox("Target Model", ["Deduplicated XGBoost", "Optimized Logistic Regression"])

            submit_manual = st.form_submit_button("🔍 Run Perimeter Inspection", type="primary")

        if submit_manual:
            test_row = pd.DataFrame([{
                "Dur": float(in_dur),
                "Proto": in_proto,
                "Sport": in_sport,
                "Dir": in_dir,
                "Dport": in_dport,
                "State": in_state,
                "sTos": float(in_stos),
                "dTos": float(in_dtos),
                "TotPkts": int(in_pkts),
                "TotBytes": int(in_bytes),
                "SrcBytes": int(in_srcbytes)
            }])

            target_pipeline = loaded_models["xgboost"] if in_eval_model == "Deduplicated XGBoost" else loaded_models["lr_optimized"]
            prob_threat = target_pipeline.predict_proba(test_row)[:, 1][0]
            thresh_active = 0.50 if in_eval_model == "Deduplicated XGBoost" else 0.80
            is_c2 = prob_threat >= thresh_active

            st.markdown("---")
            st.markdown("### Threat Classification Result")

            col_res1, col_res2 = st.columns([1, 1.4])
            with col_res1:
                if is_c2:
                    st.error(f"🚨 POTENTIAL BOTNET C2 ACTIVITY DETECTED")
                    st.markdown(f"**Confidence Score:** `{prob_threat*100:.2f}%`")
                    st.markdown(f"**Decision Threshold:** `{thresh_active:.2f}`")
                    st.markdown("Flow exhibits packet size, port, and duration metrics highly correlated with command-and-control beaconing.")
                else:
                    st.success("✓ BENIGN / NORMAL NETWORK FLOW")
                    st.markdown(f"**C2 Risk Probability:** `{prob_threat*100:.2f}%`")
                    st.markdown(f"**Decision Threshold:** `{thresh_active:.2f}`")
                    st.markdown("Flow characteristics conform to expected legitimate campus/enterprise communications.")

            with col_res2:
                # Risk Gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob_threat * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "C2 Threat Risk Gauge (%)", 'font': {'color': "#F8FAFC", 'size': 14}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': "#94A3B8"},
                        'bar': {'color': "#EF4444" if is_c2 else "#10B981"},
                        'steps': [
                            {'range': [0, 40], 'color': "rgba(16, 185, 129, 0.15)"},
                            {'range': [40, 75], 'color': "rgba(245, 158, 11, 0.15)"},
                            {'range': [75, 100], 'color': "rgba(239, 68, 68, 0.25)"}
                        ],
                        'threshold': {
                            'line': {'color': "#22D3EE", 'width': 3},
                            'thickness': 0.75,
                            'value': thresh_active * 100
                        }
                    }
                ))
                fig_gauge.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=220,
                    margin=dict(t=25, b=10, l=20, r=20),
                    font=dict(family="Inter, sans-serif")
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

# ==============================================================================
# PAGE 4: SECURITY ALERTS (TRIAGE, 3-MODEL SELECTION & XAI INVESTIGATION)
# ==============================================================================

elif selected_page == "Security Alerts":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">🚨 Security Incident Alerts &amp; Triage</div>
        <div class="cyber-section-caption">Investigate high-confidence C2 detections, compare model explainers, and audit misclassifications.</div>
    </div>
    """, unsafe_allow_html=True)

    col_m_select, col_thresh = st.columns([1.5, 1])
    with col_m_select:
        alert_model_name = st.selectbox(
            "Select Triage Model",
            ["Deduplicated XGBoost [Recommended]", "Optimized Logistic Regression", "Baseline Logistic Regression"]
        )
    with col_thresh:
        if alert_model_name == "Deduplicated XGBoost [Recommended]":
            eval_key = "xgboost"
            model_obj = loaded_models["xgboost"]
        elif alert_model_name == "Optimized Logistic Regression":
            eval_key = "optimized_lr"
            model_obj = loaded_models["lr_optimized"]
        else:
            eval_key = "baseline_lr"
            model_obj = loaded_models["lr_baseline"]

        current_eval = eval_data[eval_key]
        st.info(f"Model: **{alert_model_name}** | Threshold: **{current_eval['threshold']:.2f}** | Test Split: 20% Stratified")

    # Prepare alerts data
    X_test_act = current_eval["X_test"].copy()
    X_test_act["Actual_Class"] = current_eval["y_test"].values
    X_test_act["C2_Probability"] = current_eval["probabilities"]
    X_test_act["Predicted_Class"] = current_eval["predictions"]

    alerts_df = X_test_act[X_test_act["Predicted_Class"] == 1].copy()
    alerts_df["Actual_Label"] = alerts_df["Actual_Class"].map({0: "Normal (FP)", 1: "Verified C2"})
    alerts_df = alerts_df.sort_values("C2_Probability", ascending=False)

    # 1. Stable, deterministic synthetic alert IDs tied to test set index
    alerts_df["Alert_ID"] = [f"ALT-{idx:05d}" for idx in alerts_df.index]

    # 2. Documented Severity Categorization
    def assign_severity(prob):
        if prob >= 0.90:
            return "CRITICAL"
        elif prob >= 0.75:
            return "HIGH"
        elif prob >= 0.50:
            return "MEDIUM"
        else:
            return "LOW"

    alerts_df["Severity"] = alerts_df["C2_Probability"].apply(assign_severity)

    # 3. Session-State Triage Store Initialization (Persists during active session)
    if "alert_triage_store" not in st.session_state:
        st.session_state.alert_triage_store = {}

    for aid in alerts_df["Alert_ID"]:
        if aid not in st.session_state.alert_triage_store:
            st.session_state.alert_triage_store[aid] = {"status": "New", "notes": ""}

    alerts_df["Triage_Status"] = [
        st.session_state.alert_triage_store.get(aid, {}).get("status", "New")
        for aid in alerts_df["Alert_ID"]
    ]
    alerts_df["Analyst_Notes"] = [
        st.session_state.alert_triage_store.get(aid, {}).get("notes", "")
        for aid in alerts_df["Alert_ID"]
    ]

    # Severity Threshold Documentation Banner
    st.markdown("""
    <div style="background:#0D1728; border:1px solid #1C2D47; border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:12px; color:#A5B4CC; display:flex; gap:16px; flex-wrap:wrap; align-items:center;">
        <span><strong>Triage Severity Thresholds:</strong></span>
        <span>🔴 <strong style="color:#EF4444;">CRITICAL</strong>: P ≥ 90%</span>
        <span>🟠 <strong style="color:#F59E0B;">HIGH</strong>: 75% ≤ P &lt; 90%</span>
        <span>🟡 <strong style="color:#FBBF24;">MEDIUM</strong>: 50% ≤ P &lt; 75%</span>
        <span>🔵 <strong style="color:#60A5FA;">LOW</strong>: P &lt; 50%</span>
        <span style="color:#64748B; margin-left:auto;">⚡ Session State: Status &amp; Notes Persisted</span>
    </div>
    """, unsafe_allow_html=True)

    # 4. Multi-Criteria Triage Filters
    st.markdown("##### 🎯 Triage &amp; Incident Filtering Console", unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns([1, 1, 1.4])
    with fc1:
        sev_filter = st.selectbox("Filter by Severity", ["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"], index=0)
    with fc2:
        stat_filter = st.selectbox("Filter by Status", ["All", "New", "Investigating", "Resolved"], index=0)
    with fc3:
        search_query = st.text_input("Search Alert ID, Port, or Protocol", placeholder="e.g. ALT-00105, 6667, tcp")

    # Apply Filters
    filtered_alerts = alerts_df.copy()
    if sev_filter != "All":
        filtered_alerts = filtered_alerts[filtered_alerts["Severity"] == sev_filter]
    if stat_filter != "All":
        filtered_alerts = filtered_alerts[filtered_alerts["Triage_Status"] == stat_filter]
    if search_query:
        sq = search_query.strip().lower()
        m_id = filtered_alerts["Alert_ID"].astype(str).str.lower().str.contains(sq)
        m_proto = filtered_alerts["Proto"].astype(str).str.lower().str.contains(sq)
        m_dport = filtered_alerts["Dport"].astype(str).str.lower().str.contains(sq)
        filtered_alerts = filtered_alerts[m_id | m_proto | m_dport]

    # Dynamic Triage Metrics
    tot_filtered = len(filtered_alerts)
    crit_count = (filtered_alerts["Severity"] == "CRITICAL").sum()
    high_count = (filtered_alerts["Severity"] == "HIGH").sum()
    inv_count = (filtered_alerts["Triage_Status"] == "Investigating").sum()
    res_count = (filtered_alerts["Triage_Status"] == "Resolved").sum()

    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Visible Alerts", f"{tot_filtered:,}")
    a2.metric("Critical (≥90%)", f"{crit_count:,}")
    a3.metric("High (75-90%)", f"{high_count:,}")
    a4.metric("Investigating", f"{inv_count:,}")
    a5.metric("Resolved", f"{res_count:,}")

    st.markdown("#### Suspicious Network Traffic Incidents")
    cols_to_display = [
        "Alert_ID", "Severity", "Triage_Status", "C2_Probability", "Actual_Label",
        "Proto", "Sport", "Dport", "Dir", "State", "TotPkts", "TotBytes", "Dur", "Analyst_Notes"
    ]
    st.dataframe(
        filtered_alerts[cols_to_display].head(100),
        use_container_width=True
    )

    # Download button for alerts (exports filtered alerts with triage status and analyst notes)
    csv_alert_export = filtered_alerts.to_csv(index=True).encode("utf-8")
    st.download_button(
        "📥 Export Filtered Alerts (CSV)",
        data=csv_alert_export,
        file_name=f"zero_c2_alerts_{eval_key}_{sev_filter.lower()}.csv",
        mime="text/csv"
    )

    st.markdown("---")

    # --- INDIVIDUAL ALERT XAI INVESTIGATION ---
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🔍 Individual Alert XAI Forensic Investigator</div>
        <div class="cyber-section-caption">Compute SHAP &amp; LIME local attributions to verify why this specific flow triggered an alert, and update analyst triage notes.</div>
    </div>
    """, unsafe_allow_html=True)

    target_alert_pool = filtered_alerts if not filtered_alerts.empty else alerts_df

    if not target_alert_pool.empty:
        alert_index_map = {row["Alert_ID"]: idx for idx, row in target_alert_pool.iterrows()}
        alert_choices = list(alert_index_map.keys())[:100]

        selected_alert_id = st.selectbox(
            "Select an Alert Record to Investigate & Triage",
            alert_choices,
            format_func=lambda aid: (
                f"{aid} | {target_alert_pool.loc[alert_index_map[aid], 'Severity']} | "
                f"Status: {target_alert_pool.loc[alert_index_map[aid], 'Triage_Status']} | "
                f"Risk: {target_alert_pool.loc[alert_index_map[aid], 'C2_Probability']*100:.1f}% | "
                f"Dport: {target_alert_pool.loc[alert_index_map[aid], 'Dport']} | "
                f"Truth: {target_alert_pool.loc[alert_index_map[aid], 'Actual_Label']}"
            )
        )

        selected_record_id = alert_index_map[selected_alert_id]

        # Analyst Triage Notes & Status Management (Session-State Persisted)
        cur_triage = st.session_state.alert_triage_store.get(selected_alert_id, {"status": "New", "notes": ""})

        st.markdown(f"**Triage Assessment for `{selected_alert_id}`:**")
        tc1, tc2 = st.columns([1, 2.5])
        with tc1:
            status_opts = ["New", "Investigating", "Resolved"]
            cur_stat_idx = status_opts.index(cur_triage.get("status", "New")) if cur_triage.get("status", "New") in status_opts else 0
            updated_status = st.radio(
                "Incident Triage Status",
                status_opts,
                index=cur_stat_idx,
                key=f"triage_stat_radio_{selected_alert_id}",
                horizontal=True
            )
        with tc2:
            updated_notes = st.text_input(
                "SOC Analyst Investigation Notes",
                value=cur_triage.get("notes", ""),
                key=f"triage_notes_input_{selected_alert_id}",
                placeholder="Enter forensic findings or triage remarks..."
            )

        # Update session store if changed
        if updated_status != cur_triage.get("status") or updated_notes != cur_triage.get("notes"):
            st.session_state.alert_triage_store[selected_alert_id] = {
                "status": updated_status,
                "notes": updated_notes
            }
            st.toast(f"Triage updated for {selected_alert_id} ({updated_status})", icon="🛡️")

        selected_row_raw = current_eval["X_test"].loc[[selected_record_id]]
        st.dataframe(selected_row_raw, use_container_width=True)

        if st.button("⚡ Generate SHAP & LIME Attributions for Flow", type="primary"):
            with st.spinner("Extracting model explanation kernels (SHAP + LIME)..."):
                preprocessor = model_obj.named_steps["preprocessor"]
                classifier = model_obj.named_steps["classifier"]

                # Process single row
                row_proc = preprocessor.transform(selected_row_raw)
                if sparse.issparse(row_proc):
                    row_proc_dense = row_proc.toarray()
                else:
                    row_proc_dense = np.asarray(row_proc)

                feature_names = [re.sub(r"[\[\]<]", "_", str(name)) for name in preprocessor.get_feature_names_out()]

                # --- 1. SHAP EXPLANATION ---
                if eval_key == "xgboost":
                    explainer_shap = shap.TreeExplainer(classifier)
                    X_df_proc = pd.DataFrame(row_proc_dense, columns=feature_names)
                    raw_shap_vals = explainer_shap.shap_values(X_df_proc)
                    if isinstance(raw_shap_vals, list):
                        shap_contributions = raw_shap_vals[1][0]
                    elif raw_shap_vals.ndim == 3:
                        shap_contributions = raw_shap_vals[0, :, 1]
                    else:
                        shap_contributions = raw_shap_vals[0]
                else:
                    # LinearExplainer for Logistic models
                    background_samp = current_eval["X_train"].sample(min(80, len(current_eval["X_train"])), random_state=42)
                    bg_proc = preprocessor.transform(background_samp)
                    explainer_shap = shap.LinearExplainer(classifier, bg_proc)
                    shap_res = explainer_shap(row_proc)
                    shap_vals_arr = shap_res.values
                    if shap_vals_arr.ndim == 3:
                        shap_contributions = shap_vals_arr[0, :, 1]
                    else:
                        shap_contributions = shap_vals_arr[0]

                # --- 2. LIME EXPLANATION ---
                background_data_lime = current_eval["X_train"].sample(min(100, len(current_eval["X_train"])), random_state=42)
                bg_proc_lime = preprocessor.transform(background_data_lime)
                bg_arr_lime = bg_proc_lime.toarray() if sparse.issparse(bg_proc_lime) else np.asarray(bg_proc_lime)

                lime_explainer = LimeTabularExplainer(
                    training_data=bg_arr_lime,
                    feature_names=feature_names,
                    class_names=["Normal", "C&C"],
                    mode="classification",
                    discretize_continuous=False,
                    random_state=42
                )
                lime_exp = lime_explainer.explain_instance(
                    data_row=row_proc_dense[0],
                    predict_fn=classifier.predict_proba,
                    num_features=12,
                    labels=(1,),
                    num_samples=400
                )
                lime_weights = lime_exp.as_list(label=1)

                # Attribution Guide Banner
                st.markdown(f"""
                <div style="background:#0D1728; border:1px solid #1C2D47; border-radius:8px; padding:8px 12px; margin-bottom:12px; font-size:11.5px; color:#A5B4CC; display:flex; gap:16px; flex-wrap:wrap; align-items:center;">
                    <span><strong>Attribution Guide:</strong></span>
                    <span>🔴 <strong style="color:#EF4444;">Positive (+)</strong>: Pushes toward C2 Alert (Malicious)</span>
                    <span>🔵 <strong style="color:#3B82F6;">Negative (-)</strong>: Suppresses C2 Score (Normal/Benign)</span>
                    <span style="color:#64748B; margin-left:auto;">Target: <code>{selected_alert_id}</code></span>
                </div>
                """, unsafe_allow_html=True)

                # Render Side-by-Side Plots with Human-Readable Labels & Accessible Colors
                shap_lime_c1, shap_lime_c2 = st.columns(2)

                with shap_lime_c1:
                    shap_df = pd.DataFrame({
                        "Feature": feature_names,
                        "SHAP_Value": shap_contributions
                    }).sort_values(by="SHAP_Value", key=abs, ascending=False).head(10)
                    shap_df["Display_Name"] = shap_df["Feature"].apply(humanize_feature_name)
                    shap_df["Impact"] = np.where(shap_df["SHAP_Value"] >= 0, "Elevates C2 Risk (+)", "Supports Normal (-)")
                    shap_df["Color"] = np.where(shap_df["SHAP_Value"] >= 0, "#EF4444", "#3B82F6")
                    shap_df = shap_df.sort_values(by="SHAP_Value", ascending=True)

                    fig_shap_bar = go.Figure()
                    fig_shap_bar.add_trace(go.Bar(
                        x=shap_df["SHAP_Value"],
                        y=shap_df["Display_Name"],
                        orientation="h",
                        marker=dict(color=shap_df["Color"], line=dict(color="rgba(255,255,255,0.15)", width=1)),
                        text=[f"{v:+.3f}" for v in shap_df["SHAP_Value"]],
                        textposition="outside",
                        textfont=dict(size=10.5, color="#E2E8F0"),
                        cliponaxis=False,
                        customdata=np.stack((shap_df["Feature"], shap_df["Impact"]), axis=-1),
                        hovertemplate="<b>%{y}</b><br>Technical: <code>%{customdata[0]}</code><br>SHAP Value: <b>%{x:+.4f}</b><br>Direction: <b>%{customdata[1]}</b><extra></extra>"
                    ))
                    fig_shap_bar.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
                    fig_shap_bar.update_layout(
                        title=dict(
                            text=f"<b>🌳 SHAP Local Attributions</b><br><span style='font-size:11.5px; font-weight:400; color:#94A3B8;'>Record: {selected_alert_id} | Risk Contribution</span>",
                            x=0.02, y=0.94,
                            font=dict(size=13, color="#F8FAFC", family="Inter, sans-serif")
                        ),
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(11,19,34,0.6)",
                        xaxis=dict(title=dict(text="SHAP Feature Value (Impact on Log-Odds)", font=dict(size=11, color="#94A3B8")), gridcolor="#1E293B"),
                        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#CBD5E1"), gridcolor="#1E293B"),
                        height=370,
                        margin=dict(l=10, r=40, t=60, b=40)
                    )
                    st.plotly_chart(fig_shap_bar, use_container_width=True)

                with shap_lime_c2:
                    lime_df = pd.DataFrame(lime_weights, columns=["Feature", "Weight"])
                    lime_df["Display_Name"] = lime_df["Feature"].apply(humanize_feature_name)
                    lime_df["Impact"] = np.where(lime_df["Weight"] >= 0, "Elevates C2 Risk (+)", "Supports Normal (-)")
                    lime_df["Color"] = np.where(lime_df["Weight"] >= 0, "#EF4444", "#3B82F6")
                    lime_df = lime_df.sort_values(by="Weight", ascending=True)

                    fig_lime_bar = go.Figure()
                    fig_lime_bar.add_trace(go.Bar(
                        x=lime_df["Weight"],
                        y=lime_df["Display_Name"],
                        orientation="h",
                        marker=dict(color=lime_df["Color"], line=dict(color="rgba(255,255,255,0.15)", width=1)),
                        text=[f"{v:+.3f}" for v in lime_df["Weight"]],
                        textposition="outside",
                        textfont=dict(size=10.5, color="#E2E8F0"),
                        cliponaxis=False,
                        customdata=np.stack((lime_df["Feature"], lime_df["Impact"]), axis=-1),
                        hovertemplate="<b>%{y}</b><br>Technical: <code>%{customdata[0]}</code><br>LIME Weight: <b>%{x:+.4f}</b><br>Direction: <b>%{customdata[1]}</b><extra></extra>"
                    ))
                    fig_lime_bar.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#94A3B8")
                    fig_lime_bar.update_layout(
                        title=dict(
                            text=f"<b>🍋 LIME Local Decision Weights</b><br><span style='font-size:11.5px; font-weight:400; color:#94A3B8;'>Record: {selected_alert_id} | Perturbation Surrogate</span>",
                            x=0.02, y=0.94,
                            font=dict(size=13, color="#F8FAFC", family="Inter, sans-serif")
                        ),
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(11,19,34,0.6)",
                        xaxis=dict(title=dict(text="LIME Local Surrogate Weight", font=dict(size=11, color="#94A3B8")), gridcolor="#1E293B"),
                        yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#CBD5E1"), gridcolor="#1E293B"),
                        height=370,
                        margin=dict(l=10, r=40, t=60, b=40)
                    )
                    st.plotly_chart(fig_lime_bar, use_container_width=True)

                # Analyst Friendly Explanation Box with Human-Readable Feature Names
                st.markdown("""
                <div class="cyber-card" style="margin-top:16px;">
                    <div style="font-size:14px; font-weight:700; color:#38BDF8; margin-bottom:8px;">
                        🛡️ Security Analyst Plain-Language Verdict
                    </div>
                """, unsafe_allow_html=True)

                top_pushing_shap = [f"<code>{humanize_feature_name(name)}</code> (+{val:.3f})" for name, val in zip(shap_df['Feature'], shap_df['SHAP_Value']) if val > 0][:3]
                top_opposing_shap = [f"<code>{humanize_feature_name(name)}</code> ({val:.3f})" for name, val in zip(shap_df['Feature'], shap_df['SHAP_Value']) if val < 0][:3]

                st.markdown(f"""
                - **Primary Drivers Elevating C2 Suspicion:** {", ".join(top_pushing_shap) if top_pushing_shap else "None"}
                - **Features Suppressing Threat Score:** {", ".join(top_opposing_shap) if top_opposing_shap else "None"}
                - **Operational Insight:** Flow was flagged primarily due to protocol/port configuration aligned with Botnet C2 infrastructure.
                </div>
                """, unsafe_allow_html=True)

    # --- MISCLASSIFIED TRAFFIC TRIAGE ---
    st.markdown("---")
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">⚖️ Misclassified Traffic Forensics (FP &amp; FN Audit)</div>
        <div class="cyber-section-caption">Understand where model assumptions failed to separate benign bursts from malicious beacons.</div>
    </div>
    """, unsafe_allow_html=True)

    tab_fp, tab_fn = st.tabs([f"False Positives ({current_eval['fp']})", f"False Negatives ({current_eval['fn']})"])

    with tab_fp:
        st.write("Benign enterprise flows incorrectly flagged as Command & Control traffic.")
        fps = X_test_act[(X_test_act["Actual_Class"] == 0) & (X_test_act["Predicted_Class"] == 1)]
        st.dataframe(fps.head(30), use_container_width=True)

    with tab_fn:
        st.write("Stealthy C2 flows missed by the model (classified as Normal).")
        fns = X_test_act[(X_test_act["Actual_Class"] == 1) & (X_test_act["Predicted_Class"] == 0)]
        st.dataframe(fns.head(30), use_container_width=True)

# ==============================================================================
# PAGE 5: MODEL PERFORMANCE (COMPREHENSIVE 3-MODEL BENCHMARK)
# ==============================================================================

elif selected_page == "Model Performance":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">📈 Model Performance &amp; Comparative Benchmarks</div>
        <div class="cyber-section-caption">Rigorous 3-Model Evaluation | Baseline Logistic Regression vs. Optimized Class-Weight LR vs. Deduplicated XGBoost</div>
    </div>
    """, unsafe_allow_html=True)

    m_base = eval_data["baseline_lr"]
    m_opt = eval_data["optimized_lr"]
    m_xgb = eval_data["xgboost"]

    # Comparative Metric Table
    st.markdown("#### Comprehensive Performance Matrix")
    comparison_table = pd.DataFrame({
        "Evaluation Metric": [
            "Decision Threshold", "Accuracy", "Precision", "Recall (C2 Detection Rate)",
            "F1-Score", "ROC-AUC", "PR-AUC", "False Positives (FP)", "False Negatives (FN)", "Test Split Size"
        ],
        "Baseline Logistic Regression": [
            f"{m_base['threshold']:.2f}", f"{m_base['accuracy']*100:.2f}%", f"{m_base['precision']*100:.2f}%",
            f"{m_base['recall']*100:.2f}%", f"{m_base['f1']*100:.2f}%", f"{m_base['roc_auc']:.4f}",
            f"{m_base['pr_auc']:.4f}", f"{m_base['fp']:,}", f"{m_base['fn']:,}", f"{len(m_base['y_test']):,}"
        ],
        "Optimized Logistic Regression": [
            f"{m_opt['threshold']:.2f}", f"{m_opt['accuracy']*100:.2f}%", f"{m_opt['precision']*100:.2f}%",
            f"{m_opt['recall']*100:.2f}%", f"{m_opt['f1']*100:.2f}%", f"{m_opt['roc_auc']:.4f}",
            f"{m_opt['pr_auc']:.4f}", f"{m_opt['fp']:,}", f"{m_opt['fn']:,}", f"{len(m_opt['y_test']):,}"
        ],
        "Deduplicated XGBoost Classifier": [
            f"{m_xgb['threshold']:.2f}", f"{m_xgb['accuracy']*100:.2f}%", f"{m_xgb['precision']*100:.2f}%",
            f"{m_xgb['recall']*100:.2f}%", f"{m_xgb['f1']*100:.2f}%", f"{m_xgb['roc_auc']:.4f}",
            f"{m_xgb['pr_auc']:.4f}", f"{m_xgb['fp']:,}", f"{m_xgb['fn']:,}", f"{len(m_xgb['y_test']):,}"
        ]
    })
    st.dataframe(comparison_table, use_container_width=True, hide_index=True)

    # Dynamic False Positive Reduction Callout
    fp_reduction = m_base['fp'] - m_opt['fp']
    fp_reduction_pct = (fp_reduction / m_base['fp']) * 100

    st.markdown(f"""
    <div class="cyber-card" style="margin-top:14px; margin-bottom:20px; border-left:4px solid #22D3EE;">
        <div style="font-size:15px; font-weight:700; color:#F8FAFC;">
            🎯 Empirically Verified False Positive Reduction: -{fp_reduction_pct:.1f}% ({fp_reduction:,} Fewer Noise Alerts)
        </div>
        <div style="font-size:12.5px; color:#94A3B8; margin-top:6px; line-height:1.6;">
            By tuning the class weights from <code>class_weight='balanced'</code> to <code>class_weight={{0:1, 1:10}}</code>
            and elevating the decision threshold from 0.50 to 0.80, False Positives plummeted from <strong>1,260 to 917</strong>
            on the identical test split. XGBoost further establishes near-zero false alert overhead (only {m_xgb['fp']} FPs) by learning complex non-linear combinations of port and packet attributes.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Side-by-Side Confusion Matrices
    st.markdown("#### Comparative Confusion Matrices")
    cm_c1, cm_c2, cm_c3 = st.columns(3)

    with cm_c1:
        st.plotly_chart(
            create_styled_confusion_matrix(m_base['cm'], "Baseline Logistic Regression"),
            use_container_width=True,
            config={"displayModeBar": False}
        )
        st.caption(f"FP: {m_base['fp']} | FN: {m_base['fn']} | Recall: {m_base['recall']*100:.2f}%")

    with cm_c2:
        st.plotly_chart(
            create_styled_confusion_matrix(m_opt['cm'], "Optimized Logistic Regression"),
            use_container_width=True,
            config={"displayModeBar": False}
        )
        st.caption(f"FP: {m_opt['fp']} (↓ {fp_reduction_pct:.1f}%) | FN: {m_opt['fn']}")

    with cm_c3:
        st.plotly_chart(
            create_styled_confusion_matrix(m_xgb['cm'], "Deduplicated XGBoost"),
            use_container_width=True,
            config={"displayModeBar": False}
        )
        st.caption(f"FP: {m_xgb['fp']} | FN: {m_xgb['fn']} | Accuracy: {m_xgb['accuracy']*100:.2f}%")

    # ROC & PR Curves Comparison Row
    st.markdown("#### Discriminative Power: ROC & Precision-Recall Curves")
    roc_col, pr_col = st.columns(2)

    with roc_col:
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=m_base['fpr'], y=m_base['tpr'],
            mode='lines', name=f"Baseline LR (AUC = {m_base['roc_auc']:.4f})",
            line=dict(color='#F59E0B', width=2)
        ))
        fig_roc.add_trace(go.Scatter(
            x=m_opt['fpr'], y=m_opt['tpr'],
            mode='lines', name=f"Optimized LR (AUC = {m_opt['roc_auc']:.4f})",
            line=dict(color='#3B82F6', width=2)
        ))
        fig_roc.add_trace(go.Scatter(
            x=m_xgb['fpr'], y=m_xgb['tpr'],
            mode='lines', name=f"Deduplicated XGBoost (AUC = {m_xgb['roc_auc']:.4f})",
            line=dict(color='#22D3EE', width=2.5)
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines', name="Chance Level",
            line=dict(dash='dash', color='#64748B', width=1)
        ))
        fig_roc.update_layout(
            title="Receiver Operating Characteristic (ROC)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
            height=340,
            margin=dict(t=35, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with pr_col:
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(
            x=m_base['recall_curve'], y=m_base['precision_curve'],
            mode='lines', name=f"Baseline LR (PR-AUC = {m_base['pr_auc']:.4f})",
            line=dict(color='#F59E0B', width=2)
        ))
        fig_pr.add_trace(go.Scatter(
            x=m_opt['recall_curve'], y=m_opt['precision_curve'],
            mode='lines', name=f"Optimized LR (PR-AUC = {m_opt['pr_auc']:.4f})",
            line=dict(color='#3B82F6', width=2)
        ))
        fig_pr.add_trace(go.Scatter(
            x=m_xgb['recall_curve'], y=m_xgb['precision_curve'],
            mode='lines', name=f"Deduplicated XGBoost (PR-AUC = {m_xgb['pr_auc']:.4f})",
            line=dict(color='#22D3EE', width=2.5)
        ))
        fig_pr.update_layout(
            title="Precision-Recall Curve (PR-AUC)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            height=340,
            margin=dict(t=35, b=20, l=20, r=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Model Governance & Architecture Metadata View
    st.markdown("---")
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">⚙️ Model Governance &amp; Architecture Specifications</div>
        <div class="cyber-section-caption">Verified artifact paths, hyperparameters, and operational deployment recommendations.</div>
    </div>
    """, unsafe_allow_html=True)

    gov_c1, gov_c2, gov_c3 = st.columns(3)
    with gov_c1:
        st.markdown("""
        <div class="cyber-card" style="height:100%;">
            <div style="font-size:13px; font-weight:700; color:#F59E0B; margin-bottom:8px;">Baseline Logistic Regression</div>
            <div style="font-size:11.5px; color:#94A3B8; line-height:1.6;">
                • <strong>Artifact:</strong> <code>results/logistic_model.joblib</code><br>
                • <strong>Penalty:</strong> L2 Regularized, C=1.0<br>
                • <strong>Class Weight:</strong> <code>balanced</code><br>
                • <strong>Decision Threshold:</strong> 0.50<br>
                • <strong>Operational Role:</strong> High-recall coarse screening (Recall: 99.16%, FP: 1,260).
            </div>
        </div>
        """, unsafe_allow_html=True)

    with gov_c2:
        st.markdown("""
        <div class="cyber-card" style="height:100%;">
            <div style="font-size:13px; font-weight:700; color:#3B82F6; margin-bottom:8px;">Optimized Logistic Regression</div>
            <div style="font-size:11.5px; color:#94A3B8; line-height:1.6;">
                • <strong>Artifact:</strong> <code>results/logistic_model_classweight_10.joblib</code><br>
                • <strong>Penalty:</strong> L2 Regularized, C=1.0<br>
                • <strong>Class Weight:</strong> <code>{0: 1, 1: 10}</code><br>
                • <strong>Decision Threshold:</strong> 0.80<br>
                • <strong>Operational Role:</strong> Cost-sensitive FP reduction (-27.2% false alarms, FP: 917).
            </div>
        </div>
        """, unsafe_allow_html=True)

    with gov_c3:
        st.markdown("""
        <div class="cyber-card" style="height:100%;">
            <div style="font-size:13px; font-weight:700; color:#22D3EE; margin-bottom:8px;">Deduplicated XGBoost Classifier</div>
            <div style="font-size:11.5px; color:#94A3B8; line-height:1.6;">
                • <strong>Artifact:</strong> <code>results/xgboost_deduplicated_model.joblib</code><br>
                • <strong>Engine:</strong> Tree Histogram (depth=6, n_est=300, lr=0.05)<br>
                • <strong>Training:</strong> Deduplicated 11-feature subset<br>
                • <strong>Decision Threshold:</strong> 0.50<br>
                • <strong>Operational Role:</strong> Production perimeter defense (Acc: 99.79%, ROC-AUC: 0.9999, FP: 15).
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# PAGE 6: EXPLAINABLE AI (SHAP & LIME RESEARCH WORKSPACE)
# ==============================================================================

elif selected_page == "Explainable AI":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">🔍 Explainable AI (XAI) Research Hub</div>
        <div class="cyber-section-caption">Empirical Global Feature Attributions | SHAP Summary Plots &amp; LIME Decision Boundaries</div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "A central contribution of ZERO C2 is demystifying machine learning detections for SOC analysts. "
        "Below are the global feature attributions derived from the deduplicated XGBoost classifier and CTU-13 Scenario 9."
    )

    # Global SHAP Summary Plot
    col_img_shap, col_table_shap = st.columns([1.2, 1])

    with col_img_shap:
        st.markdown("#### Global SHAP Summary Plot (XGBoost)")
        shap_plot_path = "results/xgboost_shap_summary.png"
        if os.path.exists(shap_plot_path):
            st.image(shap_plot_path, use_container_width=True)
        elif os.path.exists("results/shap_feature_importance.png"):
            st.image("results/shap_feature_importance.png", use_container_width=True)
        else:
            st.warning("SHAP summary plot not found on disk.")

    with col_table_shap:
        st.markdown("#### Top Ranked Global SHAP Features")
        if artifacts["xgb_shap_importance"] is not None:
            top_shap = artifacts["xgb_shap_importance"].head(10).copy()
            top_shap["Rank"] = range(1, len(top_shap) + 1)
            top_shap["Display_Name"] = top_shap["Feature"].apply(humanize_feature_name)
            top_shap["Mean_Absolute_SHAP"] = top_shap["Mean_Absolute_SHAP"].round(4)

            # Interactive Plotly horizontal bar chart for Global SHAP
            fig_top_shap = go.Figure()
            fig_top_shap.add_trace(go.Bar(
                x=top_shap["Mean_Absolute_SHAP"],
                y=top_shap["Display_Name"],
                orientation="h",
                marker=dict(
                    color=top_shap["Mean_Absolute_SHAP"],
                    colorscale=[[0, "#1E3A8A"], [1, "#22D3EE"]],
                    line=dict(color="rgba(34,211,238,0.4)", width=1)
                ),
                text=[f"{v:.3f}" for v in top_shap["Mean_Absolute_SHAP"]],
                textposition="outside",
                textfont=dict(size=10.5, color="#E2E8F0"),
                cliponaxis=False,
                customdata=top_shap["Feature"],
                hovertemplate="<b>%{y}</b><br>Technical: <code>%{customdata}</code><br>Mean |SHAP| Impact: <b>%{x:.4f}</b><extra></extra>"
            ))
            fig_top_shap.update_layout(
                title=dict(text="<b>Top 10 Global Features (XGBoost)</b>", font=dict(size=13, color="#F8FAFC")),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(11,19,34,0.6)",
                yaxis=dict(autorange="reversed", tickfont=dict(size=10.5, color="#CBD5E1")),
                xaxis=dict(title=dict(text="Mean |SHAP Value|", font=dict(size=11, color="#94A3B8")), gridcolor="#1E293B"),
                height=340,
                margin=dict(l=10, r=40, t=40, b=35)
            )
            st.plotly_chart(fig_top_shap, use_container_width=True)

            st.dataframe(
                top_shap[["Rank", "Display_Name", "Feature", "Mean_Absolute_SHAP"]].rename(
                    columns={"Display_Name": "Analyst Feature Label", "Feature": "Technical Name", "Mean_Absolute_SHAP": "Mean |SHAP|"}
                ),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Loading SHAP feature importance table...")

    st.markdown("---")

    # LIME Benign vs Malicious Case Studies
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🍋 LIME Local Decision Boundaries: Benign vs. C2 Flows</div>
        <div class="cyber-section-caption">Comparing local linear surrogate weights across contrasting traffic profiles with human-readable attributions.</div>
    </div>
    """, unsafe_allow_html=True)

    # Explanation Color Scheme & Sign Legend Callout
    st.markdown("""
    <div style="background:#0D1728; border:1px solid #1C2D47; border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:12px; color:#A5B4CC; display:flex; gap:18px; flex-wrap:wrap; align-items:center;">
        <span><strong>Feature Contribution Guide:</strong></span>
        <span>🔴 <strong style="color:#EF4444;">Positive Weight (+)</strong>: Pushes prediction toward <strong>Botnet C&C (Malicious)</strong></span>
        <span>🔵 <strong style="color:#3B82F6;">Negative Weight (-)</strong>: Pushes prediction toward <strong>Normal / Benign</strong></span>
        <span style="color:#64748B; margin-left:auto;">Model: Baseline Logistic Regression | Local Surrogates</span>
    </div>
    """, unsafe_allow_html=True)

    lime_col1, lime_col2 = st.columns(2)

    with lime_col1:
        fig_lime_benign = create_local_explanation_figure(
            LIME_BENIGN_LOCAL_WEIGHTS,
            title="Local Explanation: Normal / Benign Flow",
            subtitle="Ground Truth: Benign Flow | Model Prediction: Benign (Normal)",
            flow_type="benign"
        )
        st.plotly_chart(fig_lime_benign, use_container_width=True)

    with lime_col2:
        fig_lime_c2 = create_local_explanation_figure(
            LIME_C2_LOCAL_WEIGHTS,
            title="Local Explanation: Malicious Botnet C&C Flow",
            subtitle="Ground Truth: Botnet C2 Flow | Model Prediction: Malicious C&C",
            flow_type="malicious"
        )
        st.plotly_chart(fig_lime_c2, use_container_width=True)

    # Expander to inspect original static PNG artifacts
    p_benign = "results/lime_explanation.png"
    p_c2 = "results/lime_c2_explanation.png"
    with st.expander("📁 View Original Static Matplotlib PNG Artifacts (Pre-computed)"):
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            if os.path.exists(p_benign):
                st.image(p_benign, caption="Raw Matplotlib Benign Case (results/lime_explanation.png)", use_container_width=True)
            else:
                st.warning("Benign LIME explanation image not found.")
        with exp_c2:
            if os.path.exists(p_c2):
                st.image(p_c2, caption="Raw Matplotlib C2 Case (results/lime_c2_explanation.png)", use_container_width=True)
            else:
                st.warning("C2 LIME explanation image not found.")

    st.markdown("""
    <div class="cyber-card" style="margin-top:16px;">
        <div style="font-size:14px; font-weight:700; color:#38BDF8; margin-bottom:6px;">
            Key Analytical Finding: Feature Attribution Disconnect
        </div>
        <div style="font-size:12.5px; color:#94A3B8; line-height:1.6;">
            While SHAP identifies specific command-and-control destination ports (e.g., <code>cat__Dport_6667</code>, <code>cat__Dport_888</code>)
            as having massive multiplicative impacts on the tree splits, LIME's perturbation sampling heavily attributes importance to linear flow volume measures (<code>num__TotBytes</code>, <code>num__TotPkts</code>).
            This highlights the vital importance of deploying dual explainability frameworks in production SOC environments.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# PAGE 7: SHAP-LIME CONSISTENCY (ACADEMIC RESEARCH EXPERIMENT & DISAGREEMENT)
# ==============================================================================

elif selected_page == "SHAP-LIME Consistency":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">⚖️ SHAP vs. LIME Consistency &amp; Stability Research</div>
        <div class="cyber-section-caption">Empirical Investigation of Explanation Disagreement, Top-K Jaccard Overlap, and Random Seed Stability</div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "A critical research question explored in this project is: **Do different Explainable AI methods agree when explaining network C2 detections?** "
        "Our experiments revealed significant divergence when transitioning from linear to non-linear tree models."
    )

    # 1. XGBoost Explanation Disagreement Chart
    st.markdown("#### 1. Top-K Feature Jaccard Similarity on XGBoost Classifier")

    if artifacts["xgb_shap_lime_comp"] is not None:
        comp_df = artifacts["xgb_shap_lime_comp"].copy()
        comp_df["Tier_Label"] = [f"Top {k} Features" for k in comp_df["Top_K"]]
        comp_df["Common_Features_Human"] = comp_df["Common_Feature_Names"].apply(
            lambda names: ", ".join([humanize_feature_name(n.strip()) for n in str(names).split(",")]) if pd.notna(names) else "None"
        )

        fig_jacc = go.Figure()
        fig_jacc.add_trace(go.Bar(
            x=comp_df["Tier_Label"],
            y=comp_df["Similarity_Percentage"],
            marker=dict(
                color=comp_df["Similarity_Percentage"],
                colorscale=[[0, "#EF4444"], [0.5, "#F59E0B"], [1, "#10B981"]],
                line=dict(color="rgba(255,255,255,0.15)", width=1)
            ),
            text=[f"{p:.2f}%" for p in comp_df["Similarity_Percentage"]],
            textposition="outside",
            textfont=dict(size=12, color="#E2E8F0"),
            cliponaxis=False,
            customdata=np.stack((comp_df["Common_Features"], comp_df["Common_Features_Human"]), axis=-1),
            hovertemplate="<b>%{x}</b><br>Jaccard Agreement: <b>%{y:.2f}%</b><br>Common Features Count: <b>%{customdata[0]}</b><br>Overlapping Features: <i>%{customdata[1]}</i><extra></extra>"
        ))
        fig_jacc.update_layout(
            title=dict(
                text="<b>SHAP vs. LIME Feature Attribution Overlap (XGBoost)</b><br><span style='font-size:11.5px; font-weight:400; color:#94A3B8;'>Empirical Jaccard Index across feature ranking depths (Divergence indicates non-linear model complexity)</span>",
                x=0.02, y=0.94,
                font=dict(size=13.5, color="#F8FAFC", family="Inter, sans-serif")
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(11,19,34,0.6)",
            yaxis=dict(
                title=dict(text="Jaccard Agreement (%)", font=dict(size=11, color="#94A3B8")),
                range=[0, 32],
                gridcolor="#1E293B"
            ),
            xaxis=dict(
                title=dict(text="Feature Ranking Depth", font=dict(size=11, color="#94A3B8")),
                gridcolor="#1E293B"
            ),
            height=320,
            margin=dict(t=55, b=35, l=10, r=20)
        )
        st.plotly_chart(fig_jacc, use_container_width=True)

        table_view = comp_df[["Tier_Label", "Similarity_Percentage", "Common_Features", "Common_Features_Human", "Common_Feature_Names"]].rename(
            columns={
                "Tier_Label": "Ranking Depth",
                "Similarity_Percentage": "Agreement (%)",
                "Common_Features": "Common Features (#)",
                "Common_Features_Human": "Overlapping Features (Analyst Labels)",
                "Common_Feature_Names": "Technical Feature Names"
            }
        )
        st.dataframe(table_view, use_container_width=True, hide_index=True)
    else:
        st.info("Loading Top-K comparison data...")

    st.markdown("""
    <div class="cyber-card" style="margin-top:14px; border-left:4px solid #EF4444;">
        <div style="font-size:14px; font-weight:700; color:#F8FAFC;">
            🚨 Empirical Research Takeaway: Low Cross-Method Agreement on Non-Linear Models
        </div>
        <div style="font-size:12.5px; color:#94A3B8; margin-top:6px; line-height:1.6;">
            On the complex XGBoost ensemble, SHAP and LIME achieve only <strong>11.11% Jaccard similarity for Top-5 features</strong>
            (sharing only <code>num__SrcBytes</code>), and only <strong>17.65% for Top-10 features</strong>.
            This demonstrates that relying on a single explanation method in security automation can yield deceptive or partial threat narratives.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # 2. Multi-Seed Stability Comparisons
    st.markdown("#### 2. Multi-Seed Robustness & Individual Stability Experiments")

    s1, s2 = st.columns(2)

    with s1:
        st.markdown("##### Multi-Seed Consistency Summary (Logistic Regression)")
        if artifacts["multiseed_summary"] is not None:
            st.code(artifacts["multiseed_summary"], language="text")
        else:
            st.code("SHAP Mean Jaccard: 0.8497\nLIME Mean Jaccard: 1.0000\nSeeds: [42, 10, 20, 30, 40]", language="text")
        st.caption("Across 5 seeds, aggregated LIME on linear models produced identical top feature sets, while SHAP averaged 84.97% overlap.")

    with s2:
        st.markdown("##### Individual LIME Stability on XGBoost")
        if artifacts["xgb_lime_individual_summary"] is not None:
            st.code(artifacts["xgb_lime_individual_summary"], language="text")
        else:
            st.code("Records: 30\nMean Jaccard: 0.5267 (52.67%)\nStd Dev: 0.1100\nSeeds: [42, 10, 20, 30, 40]", language="text")
        st.caption("When explaining identical individual flows across 5 random seeds, LIME explanation sets shifted by nearly 48% (Mean Jaccard: 52.67%).")

    # Optional Live Demonstration Button (Non-blocking)
    st.markdown("---")
    st.markdown("#### 3. Live 10-Flow Demonstration (On-Demand)")
    st.write("Execute a real-time comparison across 10 sample C2 alerts (cached to avoid UI freezing).")

    if st.button("▶ Run Live 10-Alert Verification"):
        with st.spinner("Computing live SHAP & LIME attributions across 10 sample alerts..."):
            model_demo = loaded_models["lr_baseline"]
            preproc = model_demo.named_steps["preprocessor"]
            clf = model_demo.named_steps["classifier"]

            feat_names = list(preproc.get_feature_names_out())
            X_test_samp = eval_data["baseline_lr"]["X_test"]
            y_test_samp = eval_data["baseline_lr"]["y_test"]
            preds_samp = eval_data["baseline_lr"]["predictions"]

            c2_hits = X_test_samp[(y_test_samp == 1) & (preds_samp == 1)].sample(10, random_state=42)
            bg_data = eval_data["baseline_lr"]["X_train"].sample(60, random_state=42)
            bg_proc = preproc.transform(bg_data)
            bg_arr = bg_proc.toarray() if sparse.issparse(bg_proc) else np.asarray(bg_proc)

            shap_exp = shap.LinearExplainer(clf, bg_proc)
            lime_exp = LimeTabularExplainer(
                training_data=bg_arr,
                feature_names=feat_names,
                class_names=["Normal", "C&C"],
                mode="classification",
                discretize_continuous=False,
                random_state=42
            )

            live_res = []
            for rec_idx, rec in c2_hits.iterrows():
                p_rec = preproc.transform(c2_hits.loc[[rec_idx]])
                p_arr = p_rec.toarray()[0] if sparse.issparse(p_rec) else np.asarray(p_rec)[0]

                s_val = shap_exp(p_rec).values
                if s_val.ndim == 3: s_val = s_val[:, :, 1]
                s_top = set(np.argsort(np.abs(s_val[0]))[::-1][:10])

                l_val = lime_exp.explain_instance(p_arr, clf.predict_proba, num_features=10, labels=(1,), num_samples=250)
                l_top = set([idx for idx, _ in sorted(l_val.local_exp[1], key=lambda x: abs(x[1]), reverse=True)[:10]])

                overlap = len(s_top & l_top)
                union = len(s_top | l_top)
                common_feats_human = [humanize_feature_name(feat_names[i]) for i in sorted(s_top & l_top)]
                live_res.append({
                    "Alert ID": f"ALT-{rec_idx:05d}",
                    "Common Features (#)": overlap,
                    "Jaccard Score": round(overlap / union, 4) if union else 0,
                    "Agreement (%)": f"{round(overlap / union * 100, 1)}%",
                    "Overlapping Attributes": ", ".join(common_feats_human) if common_feats_human else "None"
                })

            live_df = pd.DataFrame(live_res)
            st.dataframe(live_df, use_container_width=True, hide_index=True)
            st.metric("Mean Sample Jaccard Score across 10 Alerts", f"{live_df['Jaccard Score'].mean():.4f}")

# ==============================================================================
# PAGE 8: TRAFFIC ANALYSIS (BEHAVIOR & PORT 80 VS. NON-PORT-80 CONDITIONS)
# ==============================================================================

elif selected_page == "Traffic Analysis":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">🌐 Network Traffic Analysis &amp; Port Conditions</div>
        <div class="cyber-section-caption">Comprehensive Protocol Profiling and Port 80 (HTTP) vs. Non-Port-80 Condition Experiments</div>
    </div>
    """, unsafe_allow_html=True)

    # 1. Flow Duration & Byte Distributions
    t_c1, t_c2 = st.columns(2)

    with t_c1:
        st.markdown("#### Flow Duration Distribution (Log Scale)")
        dur_df = raw_df[["Dur", "Target"]].copy()
        dur_df["Traffic"] = dur_df["Target"].map({0: "Normal", 1: "C&C"})
        dur_df["Log_Dur"] = np.log10(dur_df["Dur"] + 1e-4)

        fig_dur = px.histogram(
            dur_df,
            x="Log_Dur",
            color="Traffic",
            barmode="overlay",
            color_discrete_map={"Normal": "#3B82F6", "C&C": "#EF4444"},
            labels={"Log_Dur": "Log10(Flow Duration in Seconds)"}
        )
        fig_dur.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(t=20, b=10, l=10, r=10)
        )
        st.plotly_chart(fig_dur, use_container_width=True)

    with t_c2:
        st.markdown("#### Source Bytes vs. Total Packets")
        sample_scatter = raw_df.sample(min(800, len(raw_df)), random_state=42).copy()
        sample_scatter["Traffic"] = sample_scatter["Target"].map({0: "Normal", 1: "C&C"})

        fig_scat = px.scatter(
            sample_scatter,
            x="TotPkts",
            y="SrcBytes",
            color="Traffic",
            color_discrete_map={"Normal": "#3B82F6", "C&C": "#EF4444"},
            log_x=True, log_y=True,
            labels={"TotPkts": "Total Packets (Log)", "SrcBytes": "Source Bytes (Log)"}
        )
        fig_scat.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(t=20, b=10, l=10, r=10)
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    st.markdown("---")

    # 2. Port Condition Analysis (Port 80 vs Non-Port-80)
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">🔍 Destination Port Condition Analysis (Port 80 vs. Non-Port-80)</div>
        <div class="cyber-section-caption">Comparing C2 explanation profiles between standard HTTP traffic and non-standard botnet ports.</div>
    </div>
    """, unsafe_allow_html=True)

    port_col1, port_col2 = st.columns(2)
    with port_col1:
        st.markdown("""
        <div class="cyber-metric-card accent-blue">
            <div class="cyber-metric-title">PORT 80 (HTTP) C2 FLOWS</div>
            <div class="cyber-metric-val">514 Records</div>
            <div class="cyber-metric-sub">Web beaconing and HTTP downloads</div>
        </div>
        """, unsafe_allow_html=True)
    with port_col2:
        st.markdown("""
        <div class="cyber-metric-card accent-amber">
            <div class="cyber-metric-title">NON-PORT-80 C2 FLOWS</div>
            <div class="cyber-metric-val">76 Records</div>
            <div class="cyber-metric-sub">IRC (6667), direct P2P, and custom high ports</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    p_img_c1, p_img_c2 = st.columns(2)
    with p_img_c1:
        st.markdown("##### SHAP Port Condition Comparison")
        if artifacts["shap_port_summary"] is not None:
            st.code(artifacts["shap_port_summary"], language="text")
        if os.path.exists("results/shap_port_conditions.png"):
            st.image("results/shap_port_conditions.png", use_container_width=True)

    with p_img_c2:
        st.markdown("##### LIME Port Condition Comparison")
        if artifacts["lime_port_summary"] is not None:
            st.code(artifacts["lime_port_summary"], language="text")
        if os.path.exists("results/lime_port_conditions.png"):
            st.image("results/lime_port_conditions.png", use_container_width=True)

    st.markdown("""
    <div class="cyber-card" style="margin-top:14px;">
        <div style="font-size:13.5px; font-weight:700; color:#38BDF8;">Interpretation of Port Experiments</div>
        <div style="font-size:12px; color:#94A3B8; margin-top:4px; line-height:1.6;">
            SHAP identified 8 common features among top-10 sets (Jaccard: 0.6667) between Port 80 and Non-Port-80 C2 flows,
            while LIME identified 9 common features (Jaccard: 0.8182).
            This demonstrates that while core volume metrics remain consistent, model explanations adapt significantly based on the target protocol port.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 3. Interactive Traffic Intelligence Explorer & Forensic Export
    st.markdown("---")
    st.markdown("""
    <div class="cyber-section-header">
        <div class="cyber-section-title">📡 Traffic Intelligence Explorer &amp; Forensic Summaries</div>
        <div class="cyber-section-caption">Filter perimeter NetFlow telemetry by protocol, destination port, or infection status, and export forensic summaries.</div>
    </div>
    """, unsafe_allow_html=True)

    tif1, tif2, tif3 = st.columns([1, 1, 1.2])
    with tif1:
        proto_options = ["All"] + sorted(list(raw_df["Proto"].dropna().unique()))
        selected_proto = st.selectbox("Filter by Protocol", proto_options, index=0)
    with tif2:
        class_filter = st.selectbox("Filter by Traffic Class", ["All Traffic", "Botnet C2 Only", "Benign Only"], index=0)
    with tif3:
        port_query = st.text_input("Filter by Destination Port", placeholder="e.g. 80, 443, 6667, 53")

    filtered_ti = raw_df.copy()
    if selected_proto != "All":
        filtered_ti = filtered_ti[filtered_ti["Proto"] == selected_proto]
    if class_filter == "Botnet C2 Only":
        filtered_ti = filtered_ti[filtered_ti["Target"] == 1]
    elif class_filter == "Benign Only":
        filtered_ti = filtered_ti[filtered_ti["Target"] == 0]
    if port_query.strip():
        pq = port_query.strip()
        filtered_ti = filtered_ti[filtered_ti["Dport"].astype(str).str.contains(pq)]

    ti_tot = len(filtered_ti)
    ti_c2 = int(filtered_ti["Target"].sum())
    ti_c2_pct = (ti_c2 / ti_tot * 100) if ti_tot > 0 else 0.0
    ti_bytes = float(filtered_ti["TotBytes"].sum())
    ti_pkts = int(filtered_ti["TotPkts"].sum())

    tm1, tm2, tm3, tm4 = st.columns(4)
    tm1.metric("Matching Flows", f"{ti_tot:,}")
    tm2.metric("Botnet C2 Flows", f"{ti_c2:,} ({ti_c2_pct:.1f}%)")
    tm3.metric("Total Packets", f"{ti_pkts:,}")
    tm4.metric("Total Bytes", f"{ti_bytes/(1024*1024):.2f} MB")

    st.markdown("##### Filtered Telemetry Records (First 100 Rows)")
    ti_display = filtered_ti.copy()
    ti_display["Traffic_Label"] = ti_display["Target"].map({0: "Benign", 1: "Botnet C2"})
    st.dataframe(ti_display.drop(columns=["Target"]).head(100), use_container_width=True)

    csv_ti_summary = filtered_ti.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Filtered Forensic Summary (CSV)",
        data=csv_ti_summary,
        file_name=f"zero_c2_forensic_intelligence_{selected_proto.lower()}_{class_filter.replace(' ', '_').lower()}.csv",
        mime="text/csv"
    )

# ==============================================================================
# PAGE 9: HOW IT WORKS (ARCHITECTURE, METHODOLOGY & TECH STACK)
# ==============================================================================

elif selected_page == "How It Works":

    st.markdown("""
    <div class="cyber-section-header" style="margin-top:0;">
        <div class="cyber-section-title">📘 System Architecture &amp; Methodology</div>
        <div class="cyber-section-caption">Comprehensive Technical Blueprint | Machine Learning Pipeline &amp; Dual Explainability Framework</div>
    </div>
    """, unsafe_allow_html=True)

    # Architecture Visual Workflow
    st.markdown("""
    <div class="cyber-card" style="margin-bottom:24px; padding:24px;">
        <div style="font-size:15px; font-weight:800; color:#F8FAFC; margin-bottom:16px;">
            END-TO-END PIPELINE ARCHITECTURE WORKFLOW
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div style="background:#0E1B2E; border:1px solid #22436A; border-radius:8px; padding:12px 14px; text-align:center; flex:1; min-width:130px;">
                <div style="font-size:18px;">🌐</div>
                <div style="font-size:12px; font-weight:700; color:#E2E8F0; margin-top:4px;">1. NetFlow Ingestion</div>
                <div style="font-size:10px; color:#64748B;">CTU-13 Scenario 9</div>
            </div>
            <div style="color:#22D3EE; font-size:18px; font-weight:bold;">→</div>
            <div style="background:#0E1B2E; border:1px solid #22436A; border-radius:8px; padding:12px 14px; text-align:center; flex:1; min-width:130px;">
                <div style="font-size:18px;">⚙️</div>
                <div style="font-size:12px; font-weight:700; color:#E2E8F0; margin-top:4px;">2. Preprocessing</div>
                <div style="font-size:10px; color:#64748B;">Median + OHE Pipeline</div>
            </div>
            <div style="color:#22D3EE; font-size:18px; font-weight:bold;">→</div>
            <div style="background:#0E1B2E; border:1px solid #22436A; border-radius:8px; padding:12px 14px; text-align:center; flex:1; min-width:130px;">
                <div style="font-size:18px;">🤖</div>
                <div style="font-size:12px; font-weight:700; color:#E2E8F0; margin-top:4px;">3. ML Detection</div>
                <div style="font-size:10px; color:#64748B;">XGBoost / Logistic Reg</div>
            </div>
            <div style="color:#22D3EE; font-size:18px; font-weight:bold;">→</div>
            <div style="background:#0E1B2E; border:1px solid #22436A; border-radius:8px; padding:12px 14px; text-align:center; flex:1; min-width:130px;">
                <div style="font-size:18px;">🔍</div>
                <div style="font-size:12px; font-weight:700; color:#E2E8F0; margin-top:4px;">4. XAI Attribution</div>
                <div style="font-size:10px; color:#64748B;">TreeSHAP &amp; LIME</div>
            </div>
            <div style="color:#22D3EE; font-size:18px; font-weight:bold;">→</div>
            <div style="background:#0E1B2E; border:1px solid #22436A; border-radius:8px; padding:12px 14px; text-align:center; flex:1; min-width:130px;">
                <div style="font-size:18px;">🚨</div>
                <div style="font-size:12px; font-weight:700; color:#E2E8F0; margin-top:4px;">5. SOC Triage</div>
                <div style="font-size:10px; color:#64748B;">Explainable Security Alerts</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 7 Step Architectural Cards
    steps = [
        ("1. Dataset Ingestion & Target Isolation",
         "The platform is trained and evaluated on CTU-13 Scenario 9 NetFlow captures collected by CTU University, Prague. "
         "Contains 21,291 selected flow records comprising verified Botnet C&C communication (Neris botnet), normal enterprise flows, and background traffic."),

        ("2. Data Preprocessing & Column Transformations",
         "Features are split into numerical (Dur, sTos, dTos, TotPkts, TotBytes, SrcBytes) and categorical (Proto, Sport, Dir, Dport, State). "
         "Numerical values use median imputation and standard scaling. Categorical values use most-frequent imputation and OneHotEncoder(min_frequency=20)."),

        ("3. Machine Learning Classification Models",
         "Three models are implemented and compared: (1) Baseline Logistic Regression with class_weight='balanced', "
         "(2) False-Positive-Tuned Logistic Regression with custom class_weight={0:1, 1:10} and threshold 0.80, and "
         "(3) Deduplicated XGBoost Classifier (300 estimators, depth 6, learning rate 0.05, tree_method='hist')."),

        ("4. Explainable AI Engine (SHAP & LIME)",
         "Integrates SHAP (Shapley Additive exPlanations) for mathematically sound cooperative-game-theoretic feature attribution "
         "and LIME (Local Interpretable Model-agnostic Explanations) for local linear surrogate perturbations."),

        ("5. Empirical Consistency & Stability Analysis",
         "Evaluates explanation robustness using Top-K Jaccard Similarity and multi-seed perturbation testing across 5 seeds [42, 10, 20, 30, 40]. "
         "Quantifies explanation divergence when transitioning between linear and non-linear tree models."),

        ("6. False Positive Reduction & Operational Trade-offs",
         "Analyzes operational trade-offs between C2 detection recall and SOC alert fatigue, achieving a verified 27.2% reduction in false positives."),

        ("7. SOC Triage & Actionable Threat Intelligence",
         "Translates mathematical feature contributions into plain-language security narratives, allowing analysts to immediately understand "
         "the network flow characteristics that drove the alert.")
    ]

    for title, desc in steps:
        with st.container():
            st.markdown(f"""
            <div class="cyber-metric-card" style="margin-bottom:12px;">
                <div style="font-size:14px; font-weight:700; color:#38BDF8; margin-bottom:4px;">{title}</div>
                <div style="font-size:12.5px; color:#94A3B8; line-height:1.6;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # Technologies Used
    st.markdown("---")
    st.markdown("#### Technology Stack & Libraries")

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.markdown("""
        **Core Engine**
        - Python 3.12+
        - Scikit-Learn
        - XGBoost (Hist)
        """)
    with t2:
        st.markdown("""
        **Explainable AI**
        - SHAP (Tree & Linear)
        - LIME Tabular
        - Scipy Sparse
        """)
    with t3:
        st.markdown("""
        **Data Processing**
        - Pandas
        - NumPy
        - Joblib Serialization
        """)
    with t4:
        st.markdown("""
        **UI & Analytics**
        - Streamlit Web Framework
        - Plotly Express & GraphObjects
        - Matplotlib
        """)

    # Academic & Research Disclaimer
    st.markdown("""
    <div class="cyber-card" style="margin-top:16px; border:1px solid #254F7E;">
        <div style="font-size:12px; font-weight:700; color:#E0F2FE;">Academic Research Notice &amp; Scope</div>
        <div style="font-size:11.5px; color:#889BB5; margin-top:4px; line-height:1.5;">
            Official Title: <em>Botnet Command and Control Traffic Identification via Explainable AI for Network Anomaly Detection (SHAP/LIME-Based), Applied to Enterprise Campus Network Perimeter Defense.</em><br>
            This system is a research prototype evaluated on the CTU-13 Scenario 9 offline NetFlow dataset. It is designed for academic demonstration and perimeter anomaly research, not as an autonomous production firewall.
        </div>
    </div>
    """, unsafe_allow_html=True)
