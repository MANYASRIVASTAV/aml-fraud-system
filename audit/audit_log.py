# ============================================
# Audit Trail Logger
# ============================================

import json
from datetime import datetime


AUDIT_FILE = "audit_logs.json"


def log_decision(customer_id, prob, decision, signals, reasons):

    entry = {

        "time": str(datetime.now()),

        "customer_id": customer_id,

        "model_version": "v1.0",

        "fraud_probability": round(float(prob), 4),

        "decision": decision,

        "signals_triggered": signals,

        "reasons": reasons
    }

    try:
        with open(AUDIT_FILE, "r") as f:
            logs = json.load(f)

    except:
        logs = []


    logs.append(entry)


    with open(AUDIT_FILE, "w") as f:
        json.dump(logs, f, indent=4)


    print("AUDIT LOG SAVED")
