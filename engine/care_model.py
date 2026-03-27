# ============================================
# Context-Aware Risk & Intelligence Engine
# ============================================

# This file contains:
# - Context analysis
# - Emergency vs Fraud detection
# - Counterparty scoring
# - Network risk
# - Multi-signal decision
# - Intent inference
# - Typology classification


# --------------------------------------------
# Counterparty Risk Mapping
# --------------------------------------------

COUNTERPARTY_RISK = {
    "Hospital": 0,
    "Family": 10,
    "Merchant": 20,
    "Wallet": 40,
    "Shell": 60,
    "Unknown": 70
}


# --------------------------------------------
# Context Analysis
# --------------------------------------------

def analyze_context(row):

    score = 0
    reasons = []

    # Income comparison
    if row["salary_vs_amount"] > 3:
        score += 20
        reasons.append("Amount exceeds income")

    # Behavior deviation
    if row["behavior_deviation"] > 1.5:
        score += 15
        reasons.append("Abnormal spending")

    # Emergency pattern
    if row["emergency_pattern"] == 1:
        score -= 15
        reasons.append("Emergency transaction")

    # Repeat spike (fraud pattern)
    if row["repeat_spike_pattern"] == 1:
        score += 20
        reasons.append("Repeated spike pattern")

    # Counterparty risk
    if row["counterparty_risk"] > 40:
        score += 20
        reasons.append("High-risk counterparty")

    # Network risk
    if row["network_risk"] > 200:
        score += 15
        reasons.append("Network/mule activity")

    return score, reasons


# --------------------------------------------
# Multi-Signal Decision Rule
# --------------------------------------------

def multi_signal_decision(prob, row):

    signals = 0

    # ML signal
    if prob >= 0.6:
        signals += 1

    # Context signal
    if row["behavior_deviation"] > 1.5:
        signals += 1

    # Counterparty signal
    if row["counterparty_risk"] > 50:
        signals += 1

    # Network signal
    if row["network_risk"] > 200:
        signals += 1

    # Velocity signal
    if row["txn_freq"] > 30:
        signals += 1


    # Final decision
    if signals >= 3:
        return "AUTO_SAR", signals

    elif signals == 2:
        return "HUMAN_REVIEW", signals

    else:
        return "NO_ACTION", signals


# --------------------------------------------
# Intent Inference Layer
# --------------------------------------------

def infer_intent(row, prob):

    # Primary orchestrator
    if row["network_risk"] > 300 and row["counterparty_risk"] > 60:
        return "Primary Orchestrator"

    # Money mule
    if row["foreign_txn"] > 8 and row["counterparty_risk"] > 40:
        return "Money Mule"

    # Active fraudster
    if prob > 0.7:
        return "Active Fraudster"

    # Victim (emergency)
    if row["emergency_pattern"] == 1:
        return "Victim"

    # Negligent user
    return "Negligent"


# --------------------------------------------
# Typology Classification
# --------------------------------------------

def classify_typology(row):

    if row["network_risk"] > 300:
        return "Money Laundering"

    if row["crypto_flag"] == 1:
        return "Crypto Fraud"

    if row["smurfing_score"] > 0.5:
        return "Structuring (Smurfing)"

    if row["foreign_txn"] > 15:
        return "Cross-Border Laundering"

    return "General Financial Fraud"
