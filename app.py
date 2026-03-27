"""
SentinelAI - AI-Powered SAR Narrative Generator with Audit Trail
Streamlit Application
=====================
A fintech compliance dashboard for AML Analysts, Compliance Officers, and Regulators.
Replicates thehReact frontend with identical UI/UX, layout, and styling.

Requirements:
    pip install streamlit pandas plotly

Run:
    streamlit run sentinel_ai_app.py
"""
import warnings
warnings.filterwarnings("ignore")
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from datetime import datetime

# 🔥 MODEL LOAD
model = joblib.load("saved_model/fraud_model.pkl")
scaler = joblib.load("saved_model/scaler.pkl")

features = [
    "amount_ngn",
    "velocity_score",
    "geo_anomaly_score",
    "spending_deviation_score",
    "txn_count_last_1h",
    "txn_count_last_24h",
    "merchant_fraud_rate",
    "channel_risk_score",
    "location_fraud_risk",
    "persona_fraud_risk",
    "is_device_shared",
    "is_ip_shared",
    "is_night_txn",
    "is_weekend"
]
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import time

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="SentinelAI — AML Compliance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — Matches the React design system exactly
# ============================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

/* === Root Variables === */
:root {
    --navy: #0A2540;
    --accent: #2E90FA;
    --secondary: #14B8A6;
    --premium: #BFA36F;
    --bg: #F7F5F2;
    --card-bg: #FFFFFF;
    --border: #E8E4DF;
    --muted: #6B7A8D;
    --risk-high: #EF4444;
    --risk-medium: #F59E0B;
    --risk-low: #22C55E;
    --text: #0A2540;
    --radius: 12px;
}

/* === Global === */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background-color: transparent !important;
}

/* === Sidebar === */
[data-testid="stSidebar"] {
    background-color: var(--navy) !important;
}
[data-testid="stSidebar"] * {
    color: #E8E4DF !important;
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stSidebar"] .stRadio label {
    padding: 8px 16px !important;
    border-radius: 8px !important;
    transition: background-color 0.2s !important;
    cursor: pointer !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background-color: rgba(46, 144, 250, 0.15) !important;
}
[data-testid="stSidebar"] .stRadio [data-checked="true"] label,
[data-testid="stSidebar"] input[type="radio"]:checked + label {
    background-color: rgba(46, 144, 250, 0.2) !important;
    color: var(--premium) !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.1) !important;
}

/* === Headings === */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--navy) !important;
}
h1 { font-size: 2.2rem !important; font-weight: 700 !important; }
h2 { font-size: 1.5rem !important; font-weight: 600 !important; }
h3 { font-size: 1.15rem !important; font-weight: 600 !important; }

/* === Card styling === */
.card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 24px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.card-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--navy);
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* === Metric cards === */
.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--navy);
}
.metric-label {
    font-size: 0.85rem;
    color: var(--muted);
    margin-bottom: 4px;
}

/* === Badges === */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: capitalize;
    border: 1px solid transparent;
}
.badge-high, .badge-critical { background: rgba(239,68,68,0.1); color: var(--risk-high); border-color: rgba(239,68,68,0.2); }
.badge-medium { background: rgba(245,158,11,0.1); color: var(--risk-medium); border-color: rgba(245,158,11,0.2); }
.badge-low { background: rgba(34,197,94,0.1); color: var(--risk-low); border-color: rgba(34,197,94,0.2); }
.badge-status { background: rgba(46,144,250,0.1); color: var(--accent); border-color: rgba(46,144,250,0.2); }
.badge-tag { background: rgba(20,184,166,0.1); color: var(--secondary); border-color: rgba(20,184,166,0.2); }

/* === Risk border cards === */
.risk-border-high { border-left: 4px solid var(--risk-high) !important; }
.risk-border-medium { border-left: 4px solid var(--risk-medium) !important; }
.risk-border-low { border-left: 4px solid var(--risk-low) !important; }
.risk-border-accent { border-left: 4px solid var(--accent) !important; }

/* === Table styling === */
.styled-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.875rem;
}
.styled-table th {
    text-align: left;
    padding: 12px 16px;
    border-bottom: 2px solid var(--border);
    color: var(--muted);
    font-weight: 600;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.styled-table td {
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    color: var(--text);
}
.styled-table tr:hover td {
    background-color: rgba(0,0,0,0.015);
}
.styled-table .flag-cell {
    background: rgba(239,68,68,0.05);
    color: var(--risk-high);
    font-size: 0.75rem;
    border-radius: 6px;
    padding: 2px 8px;
}
.styled-table .link-cell {
    color: var(--accent);
    font-weight: 500;
    cursor: pointer;
}

/* === Timeline === */
.timeline-line {
    position: relative;
    padding-left: 32px;
    margin-left: 12px;
    border-left: 2px solid var(--border);
}
.timeline-entry {
    position: relative;
    padding-bottom: 20px;
}
.timeline-dot {
    position: absolute;
    left: -39px;
    top: 4px;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 2px solid;
}
.timeline-dot-ai { border-color: var(--accent); background: rgba(46,144,250,0.2); }
.timeline-dot-human { border-color: var(--premium); background: rgba(191,163,111,0.2); }

/* === Confidence bar === */
.conf-bar-track {
    height: 6px;
    background: var(--border);
    border-radius: 99px;
    overflow: hidden;
    margin-top: 6px;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 99px;
    background: var(--accent);
}

/* === Insight cards === */
.insight-high { background: rgba(239,68,68,0.05); border: 1px solid rgba(239,68,68,0.1); border-radius: var(--radius); padding: 16px; margin-bottom: 12px; }
.insight-medium { background: rgba(245,158,11,0.05); border: 1px solid rgba(245,158,11,0.1); border-radius: var(--radius); padding: 16px; margin-bottom: 12px; }
.insight-accent { background: rgba(46,144,250,0.05); border: 1px solid rgba(46,144,250,0.1); border-radius: var(--radius); padding: 16px; margin-bottom: 12px; }
.insight-premium { background: rgba(191,163,111,0.05); border: 1px solid rgba(191,163,111,0.1); border-radius: var(--radius); padding: 16px; }

/* === Sentence explainability === */
.sentence-btn {
    width: 100%;
    text-align: left;
    padding: 16px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--card-bg);
    cursor: pointer;
    margin-bottom: 8px;
    transition: all 0.2s;
}
.sentence-btn:hover { background: rgba(0,0,0,0.015); }
.sentence-btn.active { border-color: var(--accent); background: rgba(46,144,250,0.05); box-shadow: 0 2px 8px rgba(46,144,250,0.1); }
.sentence-source-panel {
    margin-left: 24px;
    padding: 16px;
    background: rgba(0,0,0,0.02);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 12px;
}

/* === Diff view === */
.diff-ai { background: rgba(239,68,68,0.05); border: 1px solid rgba(239,68,68,0.2); border-radius: var(--radius); padding: 16px; }
.diff-human { background: rgba(34,197,94,0.05); border: 1px solid rgba(34,197,94,0.2); border-radius: var(--radius); padding: 16px; }

/* === Buttons === */
.stButton > button {
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    transition: all 0.2s !important;
}

/* === Misc === */
.subtitle { color: var(--muted); font-size: 0.95rem; margin-top: -8px; margin-bottom: 32px; }
.section-gap { margin-bottom: 32px; }

/* Hide default streamlit branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================
# MOCK DATA
# ============================================================

CASES = [
    {"id": "c1", "caseNumber": "SAR-2024-001", "customerName": "Meridian Holdings LLC", "customerId": "CUS-88421", "status": "under_review", "riskLevel": "high", "assignedTo": "Sarah Chen", "createdAt": "2024-01-15", "updatedAt": "2024-01-18", "type": "Structuring", "totalAmount": 847500, "transactionCount": 34, "summary": "Multiple cash deposits just below $10,000 threshold across 5 branches over 3 weeks."},
    {"id": "c2", "caseNumber": "SAR-2024-002", "customerName": "Atlas Import-Export Co", "customerId": "CUS-76215", "status": "open", "riskLevel": "high", "assignedTo": "Michael Torres", "createdAt": "2024-01-20", "updatedAt": "2024-01-22", "type": "Layering", "totalAmount": 2340000, "transactionCount": 18, "summary": "Complex wire transfer patterns through multiple shell companies in high-risk jurisdictions."},
    {"id": "c3", "caseNumber": "SAR-2024-003", "customerName": "James Whitmore", "customerId": "CUS-93102", "status": "escalated", "riskLevel": "medium", "assignedTo": "Lisa Park", "createdAt": "2024-02-01", "updatedAt": "2024-02-05", "type": "Unusual Activity", "totalAmount": 125000, "transactionCount": 8, "summary": "Sudden high-value transactions inconsistent with customer profile and stated income."},
    {"id": "c4", "caseNumber": "SAR-2024-004", "customerName": "Pinnacle Ventures Inc", "customerId": "CUS-61884", "status": "open", "riskLevel": "medium", "assignedTo": "David Kim", "createdAt": "2024-02-10", "updatedAt": "2024-02-12", "type": "Rapid Movement", "totalAmount": 560000, "transactionCount": 22, "summary": "Funds received and transferred out within 24 hours across multiple accounts."},
    {"id": "c5", "caseNumber": "SAR-2024-005", "customerName": "Elena Rodriguez", "customerId": "CUS-44219", "status": "closed", "riskLevel": "low", "assignedTo": "Sarah Chen", "createdAt": "2024-02-15", "updatedAt": "2024-02-20", "type": "Third-Party Transfers", "totalAmount": 45000, "transactionCount": 6, "summary": "Multiple third-party transfers to unrelated individuals. Cleared after review."},
    {"id": "c6", "caseNumber": "SAR-2024-006", "customerName": "Oceanic Trading Group", "customerId": "CUS-55723", "status": "under_review", "riskLevel": "high", "assignedTo": "Michael Torres", "createdAt": "2024-03-01", "updatedAt": "2024-03-04", "type": "Trade-Based Laundering", "totalAmount": 4200000, "transactionCount": 45, "summary": "Overvalued invoices for commodity imports with discrepancies in shipping records."},
]

TRANSACTIONS = [
    {"id": "t1", "caseId": "c1", "date": "2024-01-03", "type": "Cash Deposit", "amount": 9800, "from": "Cash", "to": "ACC-8842-01", "desc": "Branch deposit - Downtown", "flag": True, "reason": "Just below CTR threshold"},
    {"id": "t2", "caseId": "c1", "date": "2024-01-04", "type": "Cash Deposit", "amount": 9500, "from": "Cash", "to": "ACC-8842-01", "desc": "Branch deposit - Midtown", "flag": True, "reason": "Just below CTR threshold"},
    {"id": "t3", "caseId": "c1", "date": "2024-01-05", "type": "Cash Deposit", "amount": 9900, "from": "Cash", "to": "ACC-8842-02", "desc": "Branch deposit - Westside", "flag": True, "reason": "Just below CTR threshold"},
    {"id": "t4", "caseId": "c1", "date": "2024-01-08", "type": "Wire Transfer", "amount": 28000, "from": "ACC-8842-01", "to": "EXT-771204", "desc": "Wire to offshore account", "flag": True, "reason": "High-risk jurisdiction"},
    {"id": "t5", "caseId": "c1", "date": "2024-01-10", "type": "Cash Deposit", "amount": 9700, "from": "Cash", "to": "ACC-8842-03", "desc": "Branch deposit - East End", "flag": True, "reason": "Pattern detected"},
    {"id": "t6", "caseId": "c2", "date": "2024-01-18", "type": "Wire Transfer", "amount": 500000, "from": "ACC-7621-01", "to": "SHELL-001", "desc": "Transfer to Bahamas entity", "flag": True, "reason": "Shell company"},
    {"id": "t7", "caseId": "c2", "date": "2024-01-19", "type": "Wire Transfer", "amount": 500000, "from": "SHELL-001", "to": "SHELL-002", "desc": "Inter-company transfer", "flag": True, "reason": "Layering pattern"},
    {"id": "t8", "caseId": "c2", "date": "2024-01-20", "type": "Wire Transfer", "amount": 490000, "from": "SHELL-002", "to": "ACC-FINAL", "desc": "Final destination account", "flag": True, "reason": "Rapid movement"},
    {"id": "t9", "caseId": "c3", "date": "2024-01-28", "type": "Wire Transfer", "amount": 75000, "from": "EXT-UNKNOWN", "to": "ACC-9310-01", "desc": "Incoming international wire", "flag": True, "reason": "Inconsistent with profile"},
    {"id": "t10", "caseId": "c3", "date": "2024-01-30", "type": "Check Deposit", "amount": 50000, "from": "Third Party", "to": "ACC-9310-01", "desc": "Third-party check", "flag": False, "reason": ""},
]

ALERTS = [
    {"id": "a1", "caseId": "c1", "severity": "critical", "type": "Structuring", "description": "34 cash deposits below $10,000 CTR threshold detected across multiple branches", "createdAt": "2024-01-15", "status": "acknowledged", "tags": ["structuring", "cash", "multi-branch"]},
    {"id": "a2", "caseId": "c2", "severity": "critical", "type": "Layering", "description": "Complex wire transfer chain through 3 shell companies in Bahamas and Cayman Islands", "createdAt": "2024-01-20", "status": "new", "tags": ["layering", "shell-company", "offshore"]},
    {"id": "a3", "caseId": "c3", "severity": "high", "type": "Unusual Activity", "description": "Wire transfer 5x larger than historical average for this customer profile", "createdAt": "2024-02-01", "status": "acknowledged", "tags": ["unusual-activity", "profile-mismatch"]},
    {"id": "a4", "caseId": "c4", "severity": "high", "type": "Rapid Movement", "description": "Funds deposited and withdrawn within 24 hours across 4 accounts", "createdAt": "2024-02-10", "status": "new", "tags": ["rapid-movement", "multi-account"]},
    {"id": "a5", "caseId": "c6", "severity": "critical", "type": "Trade-Based Laundering", "description": "Invoice amounts exceed fair market value by 300% for declared commodities", "createdAt": "2024-03-01", "status": "new", "tags": ["trade-based", "over-invoicing", "commodities"]},
    {"id": "a6", "caseId": "c1", "severity": "medium", "type": "Velocity", "description": "Deposit frequency increased 400% compared to prior 6-month average", "createdAt": "2024-01-16", "status": "resolved", "tags": ["velocity", "pattern-change"]},
    {"id": "a7", "caseId": "c5", "severity": "low", "type": "Third-Party", "description": "Multiple transfers to unrelated individuals not previously seen", "createdAt": "2024-02-15", "status": "resolved", "tags": ["third-party", "new-recipients"]},
]

REPORTS = [
    {
        "id": "r1", "caseId": "c1", "caseNumber": "SAR-2024-001", "customerName": "Meridian Holdings LLC",
        "status": "review", "riskScore": 92, "createdAt": "2024-01-18", "updatedAt": "2024-01-19",
        "narrative": {
            "introduction": "This Suspicious Activity Report is filed regarding Meridian Holdings LLC (Customer ID: CUS-88421), a Delaware-registered limited liability company that has maintained accounts with the institution since March 2022. The activity described herein occurred between January 3, 2024 and January 15, 2024.",
            "customerProfile": "Meridian Holdings LLC is registered as a consulting firm with stated annual revenue of $500,000. The company's beneficial owner is Robert J. Caldwell, who opened the accounts citing domestic business operations. The customer maintains three checking accounts across multiple branches. Historical transaction patterns show average monthly deposits of $15,000-$20,000, primarily via ACH and check deposits.",
            "transactionAnalysis": "Between January 3 and January 15, 2024, 34 cash deposits totaling $847,500 were made across 5 branch locations. Individual deposit amounts ranged from $8,200 to $9,900, all falling below the $10,000 Currency Transaction Report (CTR) threshold. Deposits were made at different branches, often on consecutive business days. On January 8, a wire transfer of $28,000 was initiated to an account held at a financial institution in the Cayman Islands.",
            "suspiciousIndicators": "The following indicators of suspicious activity were identified: (1) Structured cash deposits deliberately kept below the $10,000 CTR reporting threshold; (2) Use of multiple branch locations to avoid detection; (3) Deposit amounts and frequency inconsistent with stated business type and historical patterns; (4) Subsequent wire transfer to a high-risk jurisdiction; (5) Total deposit volume represents a 4,200% increase over the prior 6-month average.",
            "conclusion": "Based on the analysis of transaction patterns, the deliberate structuring of deposits below the CTR threshold, and the subsequent movement of funds to a high-risk jurisdiction, this activity is being reported as suspicious. The institution recommends continued monitoring and potential account restrictions pending further investigation.",
        }
    },
    {
        "id": "r2", "caseId": "c2", "caseNumber": "SAR-2024-002", "customerName": "Atlas Import-Export Co",
        "status": "draft", "riskScore": 88, "createdAt": "2024-01-22", "updatedAt": "2024-01-22",
        "narrative": {
            "introduction": "This SAR pertains to Atlas Import-Export Co (CUS-76215), flagged for complex layering activity involving multiple shell entities across high-risk jurisdictions.",
            "customerProfile": "Atlas Import-Export Co is a Florida-registered corporation engaged in international trade. The company was established in 2021 with stated revenue of $3M annually.",
            "transactionAnalysis": "18 wire transfers totaling $2,340,000 were traced through a chain of three shell companies registered in the Bahamas and Cayman Islands.",
            "suspiciousIndicators": "Key indicators include: (1) Use of shell companies with no apparent business purpose; (2) Rapid fund movement through multiple jurisdictions; (3) Transaction amounts inconsistent with trade documentation.",
            "conclusion": "The layering pattern and use of offshore shell companies strongly suggest money laundering activity. Immediate escalation recommended.",
        }
    },
    {
        "id": "r3", "caseId": "c5", "caseNumber": "SAR-2024-005", "customerName": "Elena Rodriguez",
        "status": "filed", "riskScore": 35, "createdAt": "2024-02-18", "updatedAt": "2024-02-20", "filedBy": "Sarah Chen",
        "narrative": {
            "introduction": "This report documents the review of third-party transfer activity associated with Elena Rodriguez (CUS-44219).",
            "customerProfile": "Elena Rodriguez is an individual account holder since 2019 with a consistent financial profile.",
            "transactionAnalysis": "6 transfers totaling $45,000 were made to 4 different individuals over a 2-week period.",
            "suspiciousIndicators": "Initial flags included transfers to previously unseen recipients. Upon review, customer provided documentation showing these were related to a family real estate transaction.",
            "conclusion": "After review, the activity was determined to be consistent with the customer's explanation. Case closed with no further action required.",
        }
    },
]

AUDIT_TRACE = {
    "reportId": "r1", "caseId": "c1",
    "inputData": {"transactionCount": 34, "totalAmount": 847500, "dateRange": "Jan 3 - Jan 15, 2024", "rulesTriggered": ["Structuring Detection", "CTR Threshold Avoidance", "Multi-Branch Pattern", "Velocity Anomaly", "High-Risk Jurisdiction Transfer"]},
    "ruleDetection": [
        {"rule": "Structuring Detection", "confidence": 0.96, "evidence": "34 deposits below $10,000 threshold across 5 branches"},
        {"rule": "CTR Threshold Avoidance", "confidence": 0.94, "evidence": "All deposit amounts between $8,200 and $9,900"},
        {"rule": "Multi-Branch Pattern", "confidence": 0.91, "evidence": "5 different branch locations used within 12 days"},
        {"rule": "Velocity Anomaly", "confidence": 0.89, "evidence": "4,200% increase in deposit volume vs 6-month average"},
        {"rule": "High-Risk Jurisdiction", "confidence": 0.85, "evidence": "Wire transfer to Cayman Islands account"},
    ],
    "aiGeneration": {
        "prompt": "Generate a SAR narrative for case SAR-2024-001 involving Meridian Holdings LLC. The subject engaged in structured cash deposits below the $10,000 CTR threshold across multiple branches, followed by wire transfers to high-risk jurisdictions.",
        "context": "Customer: Meridian Holdings LLC (CUS-88421), Delaware LLC, consulting firm. Beneficial owner: Robert J. Caldwell. 3 checking accounts. Historical avg: $15-20K/month. Alert period: Jan 3-15, 2024. 34 cash deposits totaling $847,500. Wire transfer of $28,000 to Cayman Islands.",
        "output": "The AI-generated narrative covered all 5 sections with detailed transaction analysis and regulatory references.",
        "model": "SAR-Generator v2.1",
        "timestamp": "2024-01-18 14:00:00",
    },
    "sentenceExplainability": [
        {"sentence": "34 cash deposits totaling $847,500 were made across 5 branch locations.", "source": "Transaction Database", "confidence": 0.99, "dataPoints": ["Transaction count: 34", "Sum: $847,500", "Unique branches: 5"]},
        {"sentence": "Individual deposit amounts ranged from $8,200 to $9,900, all falling below the $10,000 CTR threshold.", "source": "Transaction Analysis Engine", "confidence": 0.98, "dataPoints": ["Min deposit: $8,200", "Max deposit: $9,900", "CTR threshold: $10,000"]},
        {"sentence": "Total deposit volume represents a 4,200% increase over the prior 6-month average.", "source": "Behavioral Analytics", "confidence": 0.95, "dataPoints": ["Current period: $847,500", "6-month avg: $20,000/month", "Increase: 4,200%"]},
        {"sentence": "A wire transfer of $28,000 was initiated to an account held at a financial institution in the Cayman Islands.", "source": "Wire Transfer Records", "confidence": 0.99, "dataPoints": ["Amount: $28,000", "Destination: Cayman Islands", "Date: Jan 8, 2024"]},
    ],
    "timeline": [
        {"timestamp": "2024-01-15 10:30", "action": "Alert Generated", "actor": "System", "actorType": "ai", "details": "Structuring detection rule triggered for Meridian Holdings LLC"},
        {"timestamp": "2024-01-15 11:00", "action": "Case Created", "actor": "System", "actorType": "ai", "details": "Case SAR-2024-001 auto-created from alert aggregation"},
        {"timestamp": "2024-01-15 14:30", "action": "Case Assigned", "actor": "Sarah Chen", "actorType": "human", "details": "Case assigned to Senior AML Analyst Sarah Chen"},
        {"timestamp": "2024-01-16 09:00", "action": "Review Started", "actor": "Sarah Chen", "actorType": "human", "details": "Manual review of transaction patterns initiated"},
        {"timestamp": "2024-01-17 15:00", "action": "Additional Data Requested", "actor": "Sarah Chen", "actorType": "human", "details": "Requested branch surveillance footage and teller notes"},
        {"timestamp": "2024-01-18 14:00", "action": "SAR Narrative Generated", "actor": "AI Engine", "actorType": "ai", "details": "AI-generated SAR narrative created using SAR-Generator v2.1"},
        {"timestamp": "2024-01-18 16:00", "action": "Narrative Edited", "actor": "Sarah Chen", "actorType": "human", "details": "Manual edits to conclusion section for regulatory precision"},
        {"timestamp": "2024-01-19 10:00", "action": "Submitted for Review", "actor": "Sarah Chen", "actorType": "human", "details": "SAR submitted to Compliance Officer for approval"},
    ],
    "humanEdits": [
        {
            "original": "Based on the analysis, this activity appears suspicious and warrants further investigation.",
            "edited": "Based on the analysis of transaction patterns, the deliberate structuring of deposits below the CTR threshold, and the subsequent movement of funds to a high-risk jurisdiction, this activity is being reported as suspicious.",
            "editor": "Sarah Chen",
            "timestamp": "2024-01-18 16:00",
        }
    ],
}

MONTHLY_RISK = [
    {"month": "Jul", "high": 12, "medium": 24, "low": 45},
    {"month": "Aug", "high": 15, "medium": 22, "low": 38},
    {"month": "Sep", "high": 18, "medium": 28, "low": 42},
    {"month": "Oct", "high": 14, "medium": 31, "low": 50},
    {"month": "Nov", "high": 20, "medium": 26, "low": 44},
    {"month": "Dec", "high": 22, "medium": 30, "low": 48},
    {"month": "Jan", "high": 25, "medium": 34, "low": 41},
    {"month": "Feb", "high": 19, "medium": 29, "low": 46},
    {"month": "Mar", "high": 28, "medium": 32, "low": 39},
]

CASE_VOLUME = [
    {"month": "Jul", "cases": 81, "sars": 12},
    {"month": "Aug", "cases": 75, "sars": 15},
    {"month": "Sep", "cases": 88, "sars": 18},
    {"month": "Oct", "cases": 95, "sars": 14},
    {"month": "Nov", "cases": 90, "sars": 20},
    {"month": "Dec", "cases": 100, "sars": 22},
    {"month": "Jan", "cases": 100, "sars": 25},
    {"month": "Feb", "cases": 94, "sars": 19},
    {"month": "Mar", "cases": 99, "sars": 28},
]

TYPOLOGY_DIST = [
    {"name": "Structuring", "value": 35},
    {"name": "Layering", "value": 25},
    {"name": "Trade-Based", "value": 15},
    {"name": "Rapid Movement", "value": 12},
    {"name": "Unusual Activity", "value": 8},
    {"name": "Third-Party", "value": 5},
]

FLAGGED_RULES = [
    {"rule": "Structuring Detection", "confidence": 96, "description": "34 deposits below $10,000 threshold"},
    {"rule": "CTR Threshold Avoidance", "confidence": 94, "description": "All amounts between $8,200-$9,900"},
    {"rule": "Multi-Branch Pattern", "confidence": 91, "description": "5 branches used within 12 days"},
    {"rule": "Velocity Anomaly", "confidence": 89, "description": "4,200% volume increase"},
    {"rule": "High-Risk Jurisdiction", "confidence": 85, "description": "Wire to Cayman Islands"},
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def fmt_currency(val):
    return f"${val:,.0f}"

def badge(text, style="status"):
    return f'<span class="badge badge-{style}">{text}</span>'

def risk_badge(level):
    return f'<span class="badge badge-{level}">{level}</span>'

def status_badge(status):
    return f'<span class="badge badge-status">{status.replace("_", " ")}</span>'


# ============================================================
# PLACEHOLDER BACKEND FUNCTIONS
# ============================================================

def generate_sar_narrative(data: dict) -> dict:
    """
    Placeholder for LLM-based SAR narrative generation.
    Replace with actual LLM call (OpenAI, Anthropic, local model, etc.)
    """
    time.sleep(2)  # Simulate AI processing
    return REPORTS[0]["narrative"]
def calculate_risk_score(data: dict) -> float:
    try:
        values = [data.get(f, 0) for f in features]
        X = np.array(values).reshape(1, -1)

        X_scaled = scaler.transform(X)
        prob = model.predict_proba(X_scaled)[0][1]

        return float(round(prob * 100, 2))

    except Exception as e:
        st.error(f"Model Error: {e}")
        return 0.0

def save_case_to_db(data: dict) -> bool:
    """
    Placeholder for PyMongo database save.
    Replace with actual MongoDB operations.
    """
    return True

def get_audit_logs(case_id: str) -> list:
    """
    Placeholder for retrieving audit logs from database.
    Replace with actual PyMongo query.
    """
    return AUDIT_TRACE["timeline"]


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "selected_case" not in st.session_state:
    st.session_state.selected_case = None
if "selected_report" not in st.session_state:
    st.session_state.selected_report = None
if "sar_narrative" not in st.session_state:
    st.session_state.sar_narrative = dict(REPORTS[0]["narrative"])
if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = []
if "user_name" not in st.session_state:
    st.session_state.user_name = "Sarah Chen"
if "user_role" not in st.session_state:
    st.session_state.user_role = "analyst"


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
        <div style="width:36px; height:36px; background:var(--premium); border-radius:8px; display:flex; align-items:center; justify-content:center; font-size:18px;">🛡️</div>
        <div>
            <div style="font-family:'Playfair Display',serif; font-weight:700; font-size:1.1rem; color:#F7F5F2;">SentinelAI</div>
            <div style="font-size:0.7rem; color:rgba(232,228,223,0.6);">AML Compliance</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    pages = ["Dashboard", "Cases", "Alerts", "Reports", "Generate SAR", "Audit Trail", "Analytics", "Settings"]
    icons = {"Dashboard": "📊", "Cases": "📁", "Alerts": "🔔", "Reports": "📄", "Generate SAR": "✍️", "Audit Trail": "🔍", "Analytics": "📈", "Settings": "⚙️"}

    for p in pages:
        if p == "Generate SAR":
            st.markdown("<div style='font-size:0.7rem; color:rgba(232,228,223,0.4); text-transform:uppercase; letter-spacing:0.1em; margin:16px 0 4px 8px;'>Tools</div>", unsafe_allow_html=True)
        if st.sidebar.button(f"{icons[p]}  {p}", key=f"nav_{p}", use_container_width=True,
                             type="primary" if st.session_state.page == p else "secondary"):
            st.session_state.page = p
            st.session_state.selected_case = None
            st.session_state.selected_report = None
            st.rerun()

    st.markdown("---")
    initials = "".join(w[0] for w in st.session_state.user_name.split())
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; padding:8px;">
        <div style="width:32px; height:32px; background:rgba(46,144,250,0.2); border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:0.75rem; font-weight:600;">{initials}</div>
        <div>
            <div style="font-size:0.85rem; font-weight:500;">{st.session_state.user_name}</div>
            <div style="font-size:0.7rem; color:rgba(232,228,223,0.5);">{st.session_state.user_role.replace('_',' ').title()}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE: DASHBOARD
# ============================================================
def page_dashboard():
    first = st.session_state.user_name.split()[0]
    st.markdown(f"# Welcome back, {first}")
    st.markdown('<p class="subtitle">Here\'s your compliance overview for today.</p>', unsafe_allow_html=True)

    high = sum(1 for c in CASES if c["riskLevel"] == "high")
    med = sum(1 for c in CASES if c["riskLevel"] == "medium")
    low = sum(1 for c in CASES if c["riskLevel"] == "low")
    new_alerts = sum(1 for a in ALERTS if a["status"] == "new")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card risk-border-high"><div class="metric-label">High Risk Cases</div><div class="metric-value">{high}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card risk-border-medium"><div class="metric-label">Medium Risk Cases</div><div class="metric-value">{med}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card risk-border-low"><div class="metric-label">Low Risk Cases</div><div class="metric-value">{low}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card risk-border-accent"><div class="metric-label">Pending Alerts</div><div class="metric-value">{new_alerts}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:32px'></div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="card"><div class="card-header">✨ AI Insights</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="insight-high"><div style="font-weight:600; color:var(--risk-high); font-size:0.85rem;">Structuring Pattern Detected</div><div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">Meridian Holdings LLC shows classic deposit structuring across 5 branches. Confidence: 96%</div></div>
        <div class="insight-medium"><div style="font-weight:600; color:var(--risk-medium); font-size:0.85rem;">Velocity Anomaly</div><div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">3 accounts show 400%+ increase in transaction volume this week.</div></div>
        <div class="insight-accent"><div style="font-weight:600; color:var(--accent); font-size:0.85rem;">SAR Ready</div><div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">2 cases have sufficient evidence for SAR generation. Review recommended.</div></div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><div class="card-header">Recent Alerts</div>', unsafe_allow_html=True)
        for a in ALERTS[:5]:
            st.markdown(f"""
            <div style="display:flex; align-items:flex-start; gap:12px; padding:10px; border-radius:8px; margin-bottom:4px;">
                {risk_badge(a['severity'])}
                <div style="min-width:0;">
                    <div style="font-size:0.85rem; font-weight:500;">{a['type']}</div>
                    <div style="font-size:0.75rem; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:200px;">{a['description']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="card"><div class="card-header">📄 Recent Reports</div>', unsafe_allow_html=True)
        for r in REPORTS:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center; padding:10px; border-radius:8px; margin-bottom:4px;">
                <div>
                    <div style="font-size:0.85rem; font-weight:500;">{r['caseNumber']}</div>
                    <div style="font-size:0.75rem; color:var(--muted);">{r['customerName']}</div>
                </div>
                <div style="text-align:right;">
                    {status_badge(r['status'])}
                    <div style="font-size:0.7rem; color:var(--muted); margin-top:4px;">{r['updatedAt']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PAGE: CASES
# ============================================================
def page_cases():
    st.markdown("# Cases")
    st.markdown('<p class="subtitle">Manage and review suspicious activity cases.</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        search = st.text_input("🔍 Search cases...", key="case_search", label_visibility="collapsed", placeholder="Search cases...")
    with col2:
        risk_filter = st.selectbox("Risk", ["all", "high", "medium", "low"], key="case_risk_filter", label_visibility="collapsed")

    filtered = [c for c in CASES
                if (not search or search.lower() in c["customerName"].lower() or search.lower() in c["caseNumber"].lower())
                and (risk_filter == "all" or c["riskLevel"] == risk_filter)]

    # Build table HTML
    rows = ""
    for c in filtered:
        rows += f"""<tr>
            <td class="link-cell">{c['caseNumber']}</td>
            <td style="font-weight:500;">{c['customerName']}</td>
            <td>{c['type']}</td>
            <td>{risk_badge(c['riskLevel'])}</td>
            <td>{status_badge(c['status'])}</td>
            <td>{fmt_currency(c['totalAmount'])}</td>
            <td style="color:var(--muted);">{c['assignedTo']}</td>
            <td style="color:var(--muted); font-size:0.8rem;">{c['updatedAt']}</td>
        </tr>"""

    st.markdown(f"""
    <div class="card" style="padding:0; overflow:hidden;">
        <table class="styled-table">
            <thead><tr>
                <th>Case #</th><th>Customer</th><th>Type</th><th>Risk</th><th>Status</th><th>Amount</th><th>Assigned To</th><th>Updated</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    # Case selection
    case_opts = {c["caseNumber"]: c["id"] for c in filtered}
    selected = st.selectbox("View case details:", ["Select a case..."] + list(case_opts.keys()), key="case_select")
    if selected != "Select a case...":
        st.session_state.selected_case = case_opts[selected]
        st.session_state.page = "Case Detail"
        st.rerun()


# ============================================================
# PAGE: CASE DETAIL
# ============================================================
def page_case_detail():
    case_id = st.session_state.selected_case
    case = next((c for c in CASES if c["id"] == case_id), None)
    if not case:
        st.error("Case not found.")
        return

    if st.button("← Back to Cases"):
        st.session_state.page = "Cases"
        st.session_state.selected_case = None
        st.rerun()

    st.markdown(f"# {case['caseNumber']}")
    st.markdown(f'<p class="subtitle">{case["customerName"]}</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">RISK LEVEL</div><div style="margin-top:8px;">{risk_badge(case["riskLevel"])}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">STATUS</div><div style="margin-top:8px;">{status_badge(case["status"])}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">TOTAL AMOUNT</div><div class="metric-value" style="font-size:1.4rem;">{fmt_currency(case["totalAmount"])}</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">TRANSACTIONS</div><div class="metric-value" style="font-size:1.4rem;">{case["transactionCount"]}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Case summary
    st.markdown(f"""
    <div class="card">
        <div class="card-header">👤 Case Summary</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:16px;">
            <div><span style="color:var(--muted); font-size:0.85rem;">Customer ID:</span> <span style="font-weight:500; margin-left:8px;">{case['customerId']}</span></div>
            <div><span style="color:var(--muted); font-size:0.85rem;">Created:</span> <span style="font-weight:500; margin-left:8px;">{case['createdAt']}</span></div>
            <div><span style="color:var(--muted); font-size:0.85rem;">Type:</span> <span style="font-weight:500; margin-left:8px;">{case['type']}</span></div>
            <div><span style="color:var(--muted); font-size:0.85rem;">Updated:</span> <span style="font-weight:500; margin-left:8px;">{case['updatedAt']}</span></div>
            <div><span style="color:var(--muted); font-size:0.85rem;">Assigned To:</span> <span style="font-weight:500; margin-left:8px;">{case['assignedTo']}</span></div>
        </div>
        <div style="margin-top:16px; background:rgba(0,0,0,0.02); border-radius:8px; padding:16px; font-size:0.85rem; color:var(--muted);">{case['summary']}</div>
    </div>
    """, unsafe_allow_html=True)

    # Transactions
    txns = [t for t in TRANSACTIONS if t["caseId"] == case_id]
    if txns:
        rows = ""
        for t in txns:
            flag_html = f'<span class="flag-cell">⚠ {t["reason"]}</span>' if t["flag"] else ""
            rows += f"<tr><td>{t['date']}</td><td>{t['type']}</td><td style='font-weight:500;'>{fmt_currency(t['amount'])}</td><td style='color:var(--muted);'>{t['from']}</td><td style='color:var(--muted);'>{t['to']}</td><td>{t['desc']}</td><td>{flag_html}</td></tr>"

        st.markdown(f"""
        <div class="card" style="padding:0; overflow:hidden;">
            <div class="card-header" style="padding:20px 24px 12px;">Transactions</div>
            <table class="styled-table">
                <thead><tr><th>Date</th><th>Type</th><th>Amount</th><th>From</th><th>To</th><th>Description</th><th>Flag</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    # Related alerts
    case_alerts = [a for a in ALERTS if a["caseId"] == case_id]
    if case_alerts:
        st.markdown('<div class="card"><div class="card-header">Related Alerts</div>', unsafe_allow_html=True)
        for a in case_alerts:
            tags_html = " ".join(f'<span class="badge badge-tag">{t}</span>' for t in a["tags"])
            st.markdown(f"""
            <div style="display:flex; gap:12px; align-items:flex-start; padding:12px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px;">
                {risk_badge(a['severity'])}
                <div style="flex:1;">
                    <div style="font-weight:500; font-size:0.85rem;">{a['type']}</div>
                    <div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">{a['description']}</div>
                    <div style="margin-top:8px; display:flex; gap:6px; flex-wrap:wrap;">{tags_html}</div>
                </div>
                <span style="font-size:0.75rem; color:var(--muted);">{a['createdAt']}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PAGE: ALERTS
# ============================================================
def page_alerts():
    st.markdown("# Alerts")
    st.markdown('<p class="subtitle">Monitor and manage suspicious activity alerts.</p>', unsafe_allow_html=True)

    for a in ALERTS:
        tags_html = " ".join(f'<span class="badge badge-tag">{t}</span>' for t in a["tags"])
        case = next((c for c in CASES if c["id"] == a["caseId"]), None)
        case_name = case["customerName"] if case else "Unknown"

        st.markdown(f"""
        <div class="card" style="display:flex; gap:16px; align-items:flex-start;">
            <div>{risk_badge(a['severity'])}</div>
            <div style="flex:1;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-weight:600;">{a['type']}</span>
                    {status_badge(a['status'])}
                </div>
                <div style="font-size:0.85rem; color:var(--muted); margin-top:6px;">{a['description']}</div>
                <div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">Customer: {case_name}</div>
                <div style="margin-top:8px; display:flex; gap:6px; flex-wrap:wrap;">{tags_html}</div>
            </div>
            <div style="font-size:0.75rem; color:var(--muted); white-space:nowrap;">{a['createdAt']}</div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PAGE: REPORTS
# ============================================================
def page_reports():
    st.markdown("# Reports")
    st.markdown('<p class="subtitle">View and manage SAR reports.</p>', unsafe_allow_html=True)

    for r in REPORTS:
        score_color = "var(--risk-high)" if r["riskScore"] >= 70 else ("var(--risk-medium)" if r["riskScore"] >= 40 else "var(--risk-low)")
        filed_by = f" • Filed by {r.get('filedBy', '')}" if r.get("filedBy") else ""

        st.markdown(f"""
        <div class="card" style="display:flex; justify-content:space-between; align-items:center;">
            <div>
                <div style="font-weight:600; font-size:1rem;">{r['caseNumber']}</div>
                <div style="font-size:0.85rem; color:var(--muted); margin-top:2px;">{r['customerName']}{filed_by}</div>
            </div>
            <div style="display:flex; align-items:center; gap:24px;">
                <div style="text-align:center;">
                    <div style="font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em;">Risk Score</div>
                    <div style="font-weight:700; font-size:1.3rem; color:{score_color};">{r['riskScore']}</div>
                </div>
                {status_badge(r['status'])}
                <div style="font-size:0.75rem; color:var(--muted);">{r['updatedAt']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Report detail selector
    report_opts = {r["caseNumber"]: r["id"] for r in REPORTS}
    selected = st.selectbox("View report details:", ["Select a report..."] + list(report_opts.keys()), key="report_select")
    if selected != "Select a report...":
        st.session_state.selected_report = report_opts[selected]
        st.session_state.page = "Report Detail"
        st.rerun()


# ============================================================
# PAGE: REPORT DETAIL
# ============================================================
def page_report_detail():
    report_id = st.session_state.selected_report
    report = next((r for r in REPORTS if r["id"] == report_id), None)
    if not report:
        st.error("Report not found.")
        return

    if st.button("← Back to Reports"):
        st.session_state.page = "Reports"
        st.session_state.selected_report = None
        st.rerun()

    st.markdown(f"# {report['caseNumber']}")
    st.markdown(f'<p class="subtitle">{report["customerName"]} — SAR Report</p>', unsafe_allow_html=True)

    score_color = "var(--risk-high)" if report["riskScore"] >= 70 else ("var(--risk-medium)" if report["riskScore"] >= 40 else "var(--risk-low)")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">RISK SCORE</div><div style="font-family:Playfair Display,serif; font-size:2rem; font-weight:700; color:{score_color};">{report["riskScore"]}/100</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">STATUS</div><div style="margin-top:8px;">{status_badge(report["status"])}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">LAST UPDATED</div><div style="margin-top:8px; font-weight:500;">{report["updatedAt"]}</div></div>', unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    narr = report["narrative"]
    sections = [("Introduction", narr["introduction"]), ("Customer Profile", narr["customerProfile"]),
                ("Transaction Analysis", narr["transactionAnalysis"]), ("Suspicious Indicators", narr["suspiciousIndicators"]),
                ("Conclusion", narr["conclusion"])]

    for title, text in sections:
        st.markdown(f"""
        <div class="card">
            <div class="card-header">{title}</div>
            <div style="font-size:0.9rem; line-height:1.7; color:var(--text);">{text}</div>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔍 View Audit Trail", use_container_width=True):
            st.session_state.page = "Audit Trail"
            st.rerun()
    with col2:
        if st.button("✍️ Edit in SAR Generator", use_container_width=True):
            st.session_state.page = "Generate SAR"
            st.rerun()


# ============================================================
# PAGE: GENERATE SAR
# ============================================================
def page_generate_sar():
    st.markdown("# Generate SAR")
    st.markdown('<p class="subtitle">AI-powered narrative generation with full explainability.</p>', unsafe_allow_html=True)

    # Action buttons
    col1, col2, col3 = st.columns(3)
    with col1:
        gen_btn = st.button("✨ Generate SAR", use_container_width=True)
    with col2:
        save_btn = st.button("💾 Save Draft", use_container_width=True)
    with col3:
        approve_btn = st.button("✅ Approve Filing", use_container_width=True)

    if gen_btn:
        with st.spinner("🤖 AI generating SAR narrative..."):
            sample_data = {
                "amount_ngn": 500000,
                "velocity_score": 6,
                "geo_anomaly_score": 0.8,
                "spending_deviation_score": 1.2,
                "txn_count_last_1h": 4,
                "txn_count_last_24h": 10,
                "merchant_fraud_rate": 0.3,
                "channel_risk_score": 0.5,
                "location_fraud_risk": 0.6,
                "persona_fraud_risk": 0.4,
                "is_device_shared": 1,
                "is_ip_shared": 0,
                "is_night_txn": 1,
                "is_weekend": 0
            }

            # 🔥 ML CALL
            risk = calculate_risk_score(sample_data)
            if risk >= 80:
                risk_type = "HIGH"
            elif risk >= 60:
                risk_type = "MEDIUM"
            else:
                risk_type = "LOW"

            st.session_state.cases.append({
                "risk": risk,
                "type": risk_type
            })

            # 🔥 LLM CALL
            result = generate_sar_narrative(sample_data)

            # SAVE
            st.session_state.sar_narrative = result
            st.session_state.audit_logs.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "action": f"SAR Generated (Risk: {risk}%)",
                "actor": "AI"
            })

        # 🔥 SHOW RESULT
        st.success(f"🔥 Risk Score: {risk}%")
        st.success("SAR narrative generated successfully!")

    if save_btn:
        st.session_state.audit_logs.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "action": "Draft Saved", "actor": st.session_state.user_name})
        st.success("Draft saved successfully!")

    if approve_btn:
        st.session_state.audit_logs.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "action": "Filing Approved", "actor": st.session_state.user_name})
        st.success("SAR approved for filing!")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Split layout
    left, right = st.columns([2, 1])

    with left:
        sections = [
            ("introduction", "✍️ Introduction"),
            ("customerProfile", "✍️ Customer Profile"),
            ("transactionAnalysis", "✍️ Transaction Analysis"),
            ("suspiciousIndicators", "⚠️ Suspicious Indicators"),
            ("conclusion", "🛡️ Conclusion"),
        ]
        for key, title in sections:
            st.markdown(f'<div class="card"><div class="card-header">{title}</div></div>', unsafe_allow_html=True)
            st.session_state.sar_narrative[key] = st.text_area(
                title, value=st.session_state.sar_narrative[key],
                height=140, key=f"sar_{key}", label_visibility="collapsed"
            )

    with right:
        # Why flagged panel
        st.markdown("""
        <div class="card insight-premium" style="border: 1px solid rgba(191,163,111,0.3);">
            <div class="card-header">✨ Why Was This Flagged?</div>
        """, unsafe_allow_html=True)

        for r in FLAGGED_RULES:
            st.markdown(f"""
            <div class="card" style="margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                    <span style="font-size:0.85rem; font-weight:500;">{r['rule']}</span>
                    <span class="badge badge-status">{r['confidence']}%</span>
                </div>
                <div style="font-size:0.8rem; color:var(--muted);">{r['description']}</div>
                <div class="conf-bar-track"><div class="conf-bar-fill" style="width:{r['confidence']}%;"></div></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # Report info
        report = REPORTS[0]
        score_color = "var(--risk-high)" if report["riskScore"] >= 70 else "var(--risk-medium)"
        st.markdown(f"""
        <div class="card">
            <div class="card-header">Report Info</div>
            <div style="font-size:0.85rem;">
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Case</span><span style="font-weight:500;">{report['caseNumber']}</span></div>
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Customer</span><span style="font-weight:500;">{report['customerName']}</span></div>
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Risk Score</span><span style="font-weight:700; color:{score_color};">{report['riskScore']}/100</span></div>
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Status</span>{status_badge(report['status'])}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PAGE: AUDIT TRAIL
# ============================================================
def page_audit():
    report = REPORTS[0]
    trace = AUDIT_TRACE

    st.markdown("# Audit Trail")
    st.markdown(f'<p class="subtitle">Full explainability for {report["caseNumber"]}</p>', unsafe_allow_html=True)

    # Case Summary
    st.markdown(f"""
    <div class="card">
        <div class="card-header">Case Summary</div>
        <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:24px;">
            <div><div style="font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em;">Case</div><div style="font-weight:500; margin-top:4px;">{report['caseNumber']}</div></div>
            <div><div style="font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em;">Customer</div><div style="font-weight:500; margin-top:4px;">{report['customerName']}</div></div>
            <div><div style="font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em;">Risk Score</div><div style="font-weight:700; color:var(--risk-high); margin-top:4px;">{report['riskScore']}/100</div></div>
            <div><div style="font-size:0.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em;">Status</div><div style="margin-top:4px;">{status_badge(report['status'])}</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Input Data
    with st.expander("📊 Input Data", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div style="font-size:0.85rem;">
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Transactions Analyzed</span><span style="font-weight:500;">{trace['inputData']['transactionCount']}</span></div>
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Total Amount</span><span style="font-weight:500;">{fmt_currency(trace['inputData']['totalAmount'])}</span></div>
                <div style="display:flex; justify-content:space-between; padding:6px 0;"><span style="color:var(--muted);">Date Range</span><span style="font-weight:500;">{trace['inputData']['dateRange']}</span></div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown('<div style="font-size:0.85rem; color:var(--muted); margin-bottom:8px;">Rules Triggered:</div>', unsafe_allow_html=True)
            tags = " ".join(f'<span class="badge badge-tag">{r}</span>' for r in trace["inputData"]["rulesTriggered"])
            st.markdown(f'<div style="display:flex; flex-wrap:wrap; gap:6px;">{tags}</div>', unsafe_allow_html=True)

    # Rule Detection
    with st.expander("⚙️ Rule Detection Results", expanded=True):
        for rd in trace["ruleDetection"]:
            pct = int(rd["confidence"] * 100)
            st.markdown(f"""
            <div style="display:flex; align-items:center; gap:16px; padding:16px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px;">
                <div style="flex:1;">
                    <div style="font-weight:500; font-size:0.85rem;">{rd['rule']}</div>
                    <div style="font-size:0.8rem; color:var(--muted); margin-top:4px;">{rd['evidence']}</div>
                </div>
                <div style="text-align:right; flex-shrink:0;">
                    <div style="font-weight:700; color:var(--accent);">{pct}%</div>
                    <div class="conf-bar-track" style="width:64px;"><div class="conf-bar-fill" style="width:{pct}%;"></div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # AI Generation Trace
    st.markdown('<div class="card"><div class="card-header">💬 AI Generation Trace</div></div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["Prompt", "Context", "Output"])
    with tab1:
        st.markdown(f"""
        <div style="background:rgba(10,37,64,0.03); border:1px solid rgba(10,37,64,0.1); border-radius:8px; padding:24px;">
            <pre style="font-size:0.85rem; white-space:pre-wrap; font-family:monospace; margin:0;">{trace['aiGeneration']['prompt']}</pre>
        </div>
        <div style="margin-top:12px; font-size:0.75rem; color:var(--muted);">Model: {trace['aiGeneration']['model']} • Generated: {trace['aiGeneration']['timestamp']}</div>
        """, unsafe_allow_html=True)
    with tab2:
        st.markdown(f"""
        <div style="background:rgba(20,184,166,0.03); border:1px solid rgba(20,184,166,0.1); border-radius:8px; padding:24px;">
            <pre style="font-size:0.85rem; white-space:pre-wrap; font-family:monospace; margin:0;">{trace['aiGeneration']['context']}</pre>
        </div>
        """, unsafe_allow_html=True)
    with tab3:
        st.markdown(f"""
        <div style="background:rgba(46,144,250,0.03); border:1px solid rgba(46,144,250,0.1); border-radius:8px; padding:24px;">
            <div style="font-size:0.85rem; line-height:1.7;">{trace['aiGeneration']['output']}</div>
        </div>
        """, unsafe_allow_html=True)

    # Sentence-Level Explainability
    st.markdown('<div class="card"><div class="card-header">👁️ Sentence-Level Explainability</div><div style="font-size:0.85rem; color:var(--muted); margin-bottom:16px;">Click any sentence to see its data provenance and confidence.</div></div>', unsafe_allow_html=True)

    for i, se in enumerate(trace["sentenceExplainability"]):
        pct = int(se["confidence"] * 100)
        with st.expander(f"ℹ️ {se['sentence']}  —  {pct}%", expanded=False):
            st.markdown(f'<div style="font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">📊 Source: {se["source"]}</div>', unsafe_allow_html=True)
            for dp in se["dataPoints"]:
                st.markdown(f'<div style="display:flex; align-items:center; gap:8px; font-size:0.85rem; margin-bottom:4px;"><div style="width:6px; height:6px; border-radius:50%; background:var(--accent);"></div>{dp}</div>', unsafe_allow_html=True)

    # Timeline
    st.markdown('<div class="card"><div class="card-header">🕐 Audit Timeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="timeline-line">', unsafe_allow_html=True)
    for entry in trace["timeline"]:
        dot_class = "timeline-dot-ai" if entry["actorType"] == "ai" else "timeline-dot-human"
        icon = "🤖" if entry["actorType"] == "ai" else "👤"
        st.markdown(f"""
        <div class="timeline-entry">
            <div class="timeline-dot {dot_class}"></div>
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
                <span style="font-size:0.85rem; font-weight:500;">{icon} {entry['action']}</span>
                <span style="font-size:0.75rem; color:var(--muted);">{entry['timestamp']}</span>
            </div>
            <div style="font-size:0.8rem; color:var(--muted);">{entry['details']}</div>
            <div style="font-size:0.7rem; color:rgba(107,122,141,0.6);">{entry['actor']}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div></div>', unsafe_allow_html=True)

    # Human vs AI Diff
    st.markdown('<div class="card"><div class="card-header">🔀 Human vs AI Comparison</div>', unsafe_allow_html=True)
    for edit in trace["humanEdits"]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="diff-ai">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:0.75rem; font-weight:600; color:var(--risk-high); text-transform:uppercase; letter-spacing:0.05em;">🤖 AI Original</span>
                </div>
                <div style="font-size:0.85rem; line-height:1.6; color:rgba(10,37,64,0.7);">{edit['original']}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="diff-human">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:0.75rem; font-weight:600; color:var(--risk-low); text-transform:uppercase; letter-spacing:0.05em;">👤 Human Edited</span>
                </div>
                <div style="font-size:0.85rem; line-height:1.6; color:rgba(10,37,64,0.7);">{edit['edited']}</div>
                <div style="font-size:0.75rem; color:var(--muted); margin-top:12px;">Edited by {edit['editor']} on {edit['timestamp']}</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PAGE: ANALYTICS
# ============================================================
def page_analytics():
    st.markdown("# Analytics")
    st.markdown('<p class="subtitle">Risk trends, case volumes, and typology distribution.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="card"><div class="card-header">Risk Distribution by Month</div></div>', unsafe_allow_html=True)
        df = pd.DataFrame(MONTHLY_RISK)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=df["month"], y=df["high"], name="High", marker_color="#EF4444"))
        fig.add_trace(go.Bar(x=df["month"], y=df["medium"], name="Medium", marker_color="#F59E0B"))
        fig.add_trace(go.Bar(x=df["month"], y=df["low"], name="Low", marker_color="#22C55E"))
        fig.update_layout(barmode="group", height=300, margin=dict(l=0,r=0,t=10,b=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Inter", size=12), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown('<div class="card"><div class="card-header">Cases & SAR Filings Over Time</div></div>', unsafe_allow_html=True)
        df = pd.DataFrame(CASE_VOLUME)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["month"], y=df["cases"], mode="lines+markers", name="Cases", line=dict(color="#2E90FA", width=2)))
        fig.add_trace(go.Scatter(x=df["month"], y=df["sars"], mode="lines+markers", name="SARs Filed", line=dict(color="#BFA36F", width=2)))
        fig.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Inter", size=12), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="card"><div class="card-header">Typology Distribution</div></div>', unsafe_allow_html=True)
    df = pd.DataFrame(TYPOLOGY_DIST)
    colors = ["#EF4444", "#F59E0B", "#14B8A6", "#2E90FA", "#BFA36F", "#94A3B8"]
    fig = px.pie(df, values="value", names="name", color_discrete_sequence=colors, hole=0)
    fig.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=0),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter", size=12))
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: SETTINGS
# ============================================================
def page_settings():
    st.markdown("# Settings")
    st.markdown('<p class="subtitle">Manage your account and preferences.</p>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card"><div class="card-header">Profile</div></div>', unsafe_allow_html=True)
        st.session_state.user_name = st.text_input("Full Name", value=st.session_state.user_name)
        st.session_state.user_role = st.selectbox("Role", ["analyst", "compliance_officer", "regulator"],
                                                   index=["analyst", "compliance_officer", "regulator"].index(st.session_state.user_role),
                                                   format_func=lambda x: x.replace("_", " ").title())
        if st.button("Save Changes"):
            st.success("Profile saved!")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-header">Preferences</div></div>', unsafe_allow_html=True)
    st.toggle("Email Notifications", value=True, help="Receive alerts via email")
    st.toggle("Auto-generate SAR Drafts", value=True, help="AI generates drafts for high-risk cases")
    st.toggle("Dark Mode", value=False, help="Switch to dark theme")


# ============================================================
# ROUTER
# ============================================================
page = st.session_state.page

if page == "Dashboard":
    page_dashboard()
elif page == "Cases":
    page_cases()
elif page == "Case Detail":
    page_case_detail()
elif page == "Alerts":
    page_alerts()
elif page == "Reports":
    page_reports()
elif page == "Report Detail":
    page_report_detail()
elif page == "Generate SAR":
    page_generate_sar()
elif page == "Audit Trail":
    page_audit()
elif page == "Analytics":
    page_analytics()
elif page == "Settings":
    page_settings()
