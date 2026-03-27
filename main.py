from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict
from fastapi.middleware.cors import CORSMiddleware

from engine.model_service import predict_transaction

app = FastAPI()

# 🔥 CORS (frontend ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================
# INPUT MODEL
# ============================================

class Transaction(BaseModel):
    amount_ngn: float
    velocity_score: float
    geo_anomaly_score: float
    spending_deviation_score: float
    txn_count_last_1h: int
    txn_count_last_24h: int
    merchant_fraud_rate: float
    channel_risk_score: float
    location_fraud_risk: float
    persona_fraud_risk: float
    is_device_shared: int
    is_ip_shared: int
    is_night_txn: int
    is_weekend: int

# ============================================
# API 1: PREDICT
# ============================================

@app.post("/predict")
def predict(txn: Transaction):
    result = predict_transaction(txn.dict())
    return result

# ============================================
# API 2: CASES (DUMMY)
# ============================================

@app.get("/cases")
def get_cases():
    return [
        {
            "case_id": 1,
            "risk_score": 0.92,
            "status": "Pending",
            "type": "AUTO_SAR"
        },
        {
            "case_id": 2,
            "risk_score": 0.65,
            "status": "Under Review",
            "type": "HUMAN_REVIEW"
        }
    ]

# ============================================
# API 3: ALERTS (DUMMY)
# ============================================

@app.get("/alerts")
def get_alerts():
    return [
        {"msg": "High risk transaction detected"},
        {"msg": "Multiple rapid transactions detected"}
    ]

@app.get("/")
def home():
    return {"msg": "AML API Running 🚨"}