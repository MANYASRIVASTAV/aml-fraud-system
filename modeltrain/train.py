import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
from utils.report_generator import generate_sar_report, generate_summary_report
import pandas as pd
import numpy as np

from utils.report_generator import generate_sar_report
from utils.llm_engine import build_prompt, generate_llm_report
from utils.storage_handler import save_reports

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from collections import Counter
import joblib

# ============================================
# STEP 1: LOAD DATA
# ============================================

data = pd.read_csv("data/real_aml.csv")
print("Dataset loaded:", data.shape)

data["is_fraud"] = data["is_fraud"].astype(int)

# ============================================
# STEP 2: CLEANING
# ============================================

drop_cols = [
    "transaction_id",
    "timestamp",
    "sender_account",
    "receiver_account",
    "ip_address",
    "device_hash"
]

data = data.drop(columns=drop_cols, errors="ignore")

# ============================================
# STEP 3: FEATURES
# ============================================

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

X = data[features]
y = data["is_fraud"]

X_original = X.copy()

# ============================================
# STEP 4: SCALING
# ============================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================
# STEP 5: SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

X_train_orig, X_test_orig, _, _ = train_test_split(
    X_original, y, test_size=0.2, stratify=y, random_state=42
)

print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# ============================================
# STEP 6: IMBALANCE HANDLING
# ============================================

scale = len(y[y == 0]) / len(y[y == 1])
print("scale_pos_weight:", scale)

# ============================================
# STEP 7: MODEL
# ============================================

model = XGBClassifier(
    n_estimators=600,
    max_depth=5,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale,
    gamma=1,
    min_child_weight=5,
    reg_alpha=2,
    reg_lambda=2,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)
print("Model trained ✅")

# ============================================
# STEP 8: SAVE MODEL
# ============================================

os.makedirs("saved_model", exist_ok=True)
joblib.dump(model, "saved_model/fraud_model.pkl")
joblib.dump(scaler, "saved_model/scaler.pkl")

# ============================================
# STEP 9: TEST PREDICTION
# ============================================

y_probs = model.predict_proba(X_test)[:, 1]
y_pred = (y_probs >= 0.30).astype(int)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nFraud Probability Stats:")
print("Max:", np.max(y_probs))
print("Mean:", np.mean(y_probs))
print("Fraud predictions:", sum(y_pred))

# ============================================
# STEP 10: DECISION ENGINE
# ============================================

def classify_case(prob, row):

    if prob >= 0.75:
        return "AUTO_SAR"

    if (
        row["txn_count_last_1h"] >= 3 and
        row["geo_anomaly_score"] > 0.6
    ):
        return "AUTO_SAR"

    elif prob >= 0.45:
        return "HUMAN_REVIEW"

    else:
        return "NO_ACTION"

# ============================================
# STEP 11: TEST DECISION
# ============================================

decisions = []

for i, prob in enumerate(y_probs):
    row = X_test_orig.iloc[i]
    decisions.append(classify_case(prob, row))

print("\n--- TEST DECISION ---")
print(Counter(decisions))

# ============================================
# STEP 12: FULL DECISION
# ============================================

y_probs_full = model.predict_proba(X_scaled)[:, 1]

MAX_SAR = int(0.03 * len(y_probs_full))
MAX_HUMAN = int(0.10 * len(y_probs_full))

sorted_idx = np.argsort(-y_probs_full)

final_decisions = ["NO_ACTION"] * len(y_probs_full)

for i, idx in enumerate(sorted_idx):

    if i < MAX_SAR:
        final_decisions[idx] = "AUTO_SAR"

    elif i < MAX_SAR + MAX_HUMAN:
        final_decisions[idx] = "HUMAN_REVIEW"

    else:
        final_decisions[idx] = "NO_ACTION"

print("\n--- FULL DECISION ---")
print(Counter(final_decisions))

# ============================================
# STEP 13: REPORT GENERATION (FIXED 🔥)
# ============================================

sar_data = []
human_data = []
seen_reports = set()

for i, decision in enumerate(final_decisions):

    row = X_original.iloc[i]
    prob = y_probs_full[i]

    # 🔴 AUTO SAR → RULE BASED (DICT)
    if decision == "AUTO_SAR":

        full_report = generate_sar_report(row, prob)  # CSV ke liye
        summary_report = generate_summary_report(row, prob)  # Mongo ke liye

        sar_data.append({
            "amount": row["amount_ngn"],
            "velocity": row["velocity_score"],
            "geo_risk": row["geo_anomaly_score"],
            "fraud_probability": prob,

            "report": full_report,
            "summary": summary_report,

            # 🔥 ADD THIS
            "audit_trail": {
                "input": {
                    "am"
                    "ount": row["amount_ngn"],
                    "velocity": row["velocity_score"],
                    "geo_risk": row["geo_anomaly_score"]
                },
                "model_output": prob,
                "decision": "AUTO_SAR",
                "rules_triggered": [
                    "high_amount" if row["amount_ngn"] > 1000000 else "",
                    "geo_anomaly" if row["geo_anomaly_score"] > 0.7 else "",
                    "high_velocity" if row["velocity_score"] > 5 else ""
                ]
            }
        })

    # 🟡 HUMAN → LLM (STRING)
    elif decision == "HUMAN_REVIEW" and prob > 0.5 and i < 1000:

        prompt = build_prompt(row, prob)
        prompt += f"\nCase ID: {i}"

        report = generate_llm_report(prompt)

        if report not in seen_reports:
            seen_reports.add(report)

            human_data.append({
                "amount": row["amount_ngn"],
                "txn_1h": row["txn_count_last_1h"],
                "fraud_probability": prob,
                "report": report
            })

# ============================================
# STEP 14: SAVE (CSV + MONGO 🔥)
# ============================================

save_reports(sar_data, human_data)

print("🔥 All reports generated & saved successfully!")