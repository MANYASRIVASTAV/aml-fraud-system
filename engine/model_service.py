import joblib
import numpy as np

# 🔥 Load once (global)
model = joblib.load("saved_model/fraud_model.pkl")
scaler = joblib.load("saved_model/scaler.pkl")

features = [
    "amount", "foreign_txn", "crypto_ratio", "salary", "txn_freq",
    "salary_vs_amount", "foreign_ratio", "high_amount_flag", "crypto_flag",
    "velocity_score", "layering_score", "round_amount", "smurfing_score",
    "offshore_score", "behavior_deviation", "is_night", "night_ratio",
    "is_weekend", "burst_score", "same_amount_ratio", "new_country_flag",
    "rolling_24h_amount", "velocity_amount_ratio", "unique_hours", "time_diversity",
    "time_ts", "user_avg_amount", "historical_max", "beyond_historical",
    "occupation_Business", "occupation_Employee", "occupation_Freelancer",
    "channel_Card", "channel_Crypto", "channel_UPI", "channel_Wire",
    "country_India", "country_Singapore", "country_UAE", "country_UK", "country_USA",
    "counterparty_Family", "counterparty_Hospital", "counterparty_Merchant",
    "counterparty_Shell", "counterparty_Unknown", "counterparty_Wallet",
]

def classify_case(prob, data):
    if prob >= 0.85:
        return "AUTO_SAR"
    elif prob >= 0.60:
        return "HUMAN_REVIEW"
    else:
        return "SAFE"

def predict_transaction(data: dict):
    try:
        values = [data.get(f, 0) for f in features]
        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)

        prob = model.predict_proba(X_scaled)[0][1]
        decision = classify_case(prob, data)

        return {
            "risk_score": float(round(prob, 4)),
            "decision": decision
        }

    except Exception as e:
        return {"error": str(e)}