import joblib
import numpy as np

# 🔥 Load once (global)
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