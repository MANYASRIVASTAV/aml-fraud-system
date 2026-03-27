import random

# ============================================
# 🔥 DYNAMIC REASONS ENGINE
# ============================================

def generate_dynamic_reasons(row, prob):

    reasons = []

    if row["amount_ngn"] > 1000000:
        reasons.append("Transaction amount significantly higher than customer's usual pattern")

    if row["velocity_score"] > 5:
        reasons.append("High transaction velocity indicating rapid fund movement")

    if row["geo_anomaly_score"] > 0.7:
        reasons.append("Transaction initiated from high-risk or unusual geographic location")

    if row.get("spending_deviation_score", 0) > 1:
        reasons.append("Spending behavior deviates from historical customer profile")

    if row.get("txn_count_last_1h", 0) > 3:
        reasons.append("Multiple transactions observed within a short time window")

    if row.get("is_night_txn", 0) == 1:
        reasons.append("Transaction occurred during unusual hours")

    if row.get("is_device_shared", 0) == 1:
        reasons.append("Transaction initiated from a shared or previously flagged device")

    if prob > 0.8:
        reasons.append("Extremely high fraud probability score")

    if not reasons:
        reasons.append("Multiple moderate risk indicators detected")

    return reasons


# ============================================
# 🔥 RANDOM RECOMMENDATION ENGINE
# ============================================

def generate_recommendation():

    actions = [
        "Immediate investigation required",
        "Escalate case to compliance team",
        "Temporarily restrict account activity",
        "Monitor account for further suspicious behavior",
        "Verify transaction with customer"
    ]

    return random.sample(actions, 2)


# ============================================
# 🔥 MAIN SAR REPORT GENERATOR
# ============================================

def generate_sar_report(row, prob):

    # 🔥 Dynamic values
    name = f"User{random.randint(1, 10000)}"
    account = f"CUST{random.randint(100000, 999999)}"
    linked = f"CUST{random.randint(100000, 999999)}"

    location = random.choice(["Mumbai", "Delhi", "Bangalore", "Hyderabad"])
    ip = f"192.168.{random.randint(1,255)}.{random.randint(1,255)}"

    txn_type = random.choice(["Transfer", "Payment", "Withdrawal"])
    merchant = random.choice(["E-commerce", "Flight Booking", "Utility Bill", "Retail"])

    # 🔥 Dynamic logic
    reasons = generate_dynamic_reasons(row, prob)
    reason_text = "\n".join([f"- {r}" for r in reasons])

    actions = generate_recommendation()
    action_text = "\n".join([f"→ {a}" for a in actions])

    # ============================================
    # 🔥 FINAL REPORT (TABULAR FORMAT)
    # ============================================

    report = f"""
==============================
🚨 SUSPICIOUS ACTIVITY REPORT
==============================

👤 CUSTOMER DETAILS
----------------------------------------
| Field              | Value            |
|--------------------|------------------|
| Customer Name      | {name} |
| Customer Account   | {account} |
| Linked Account     | {linked} |

🏦 TRANSACTION DETAILS
----------------------------------------
| Field              | Value            |
|--------------------|------------------|
| Amount             | ₹{round(row['amount_ngn'],2)} |
| Transaction Type   | {txn_type} |
| Merchant Category  | {merchant} |
| Timestamp          | 2024-01-01 10:00:00 |

🌍 LOCATION & NETWORK
----------------------------------------
| Field              | Value            |
|--------------------|------------------|
| Location           | {location} |
| IP Address         | {ip} |
| Geo Risk Score     | {round(row['geo_anomaly_score'],2)} |
| Device Shared      | {row.get('is_device_shared',0)} |

📊 BEHAVIOR ANALYSIS
----------------------------------------
| Field              | Value            |
|--------------------|------------------|
| Velocity Score     | {row['velocity_score']} |
| Spending Deviation | {round(row.get('spending_deviation_score',0),2)} |
| Txn Count (1h)     | {row.get('txn_count_last_1h',0)} |
| Txn Count (24h)    | {row.get('txn_count_last_24h',0)} |

📌 RISK SUMMARY
----------------------------------------
| Field              | Value            |
|--------------------|------------------|
| Fraud Probability  | {round(prob,3)} |

⚠️ REASONS FOR FLAGGING
----------------------------------------
{reason_text}

🛑 RECOMMENDATION
----------------------------------------
{action_text}
"""

    return report

def generate_summary_report(row, prob):

    reasons = []

    if row["amount_ngn"] > 1000000:
        reasons.append("high amount")

    if row["velocity_score"] > 5:
        reasons.append("high velocity")

    if row["geo_anomaly_score"] > 0.7:
        reasons.append("geo anomaly")

    if row.get("spending_deviation_score", 0) > 1:
        reasons.append("unusual spending")

    if not reasons:
        reasons.append("moderate risk")

    return {
        "summary": f"Suspicious: {', '.join(reasons)}",
        "risk_score": float(round(prob, 2)),
        "action": "Investigate" if prob > 0.7 else "Monitor"
    }