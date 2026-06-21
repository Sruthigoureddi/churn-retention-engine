# ============================================================
# 06_retention_engine.py  ·  Pure logic — no Streamlit
# ============================================================
# Imported by 06_app.py.  Do NOT run directly.
#
# ENCODING CONTRACT (must stay in sync with NB03):
#
#  NB03 STEP 1 — drop these before any encoding:
#    is_negative_feedback, feedback_sentiment,
#    membership_rank, is_premium_member
#
#  NB03 STEP 2 — get_dummies(drop_first=True) on these 13 cols:
#    gender, region_category, membership_category,
#    joined_through_referral, preferred_offer_types,
#    medium_of_operation, internet_option,
#    used_special_discount, offer_application_preference,
#    past_complaint, complaint_status,
#    feedback_sentiment*,  RFM_segment
#    (*feedback_sentiment was dropped in Step 1, so it is
#     ABSENT when get_dummies runs → no OHE columns for it)
#
#  NB03 STEP 3 — LabelEncoder (alphabetical fit) on 4 ordinal cols:
#    tenure_bucket   → {2-3_years:0, 3-4_years:1, 4-5_years:2,
#                        5+_years:3, unknown:4}
#    last_visit_period → {afternoon:0, evening:1, morning:2,
#                          night:3, unknown:4}
#    txn_value_bucket  → {high:0, low:1, mid:2, premium:3}
#    feedback          → {No reason specified:0,
#                          Poor Customer Service:1,
#                          Poor Product Quality:2,
#                          Poor Website:3,
#                          Products always in Stock:4,
#                          Quality Customer Care:5,
#                          Reasonable Price:6,
#                          Too many ads:7,
#                          User Friendly Website:8}
# ============================================================

import os, re, json
import numpy as np
import pandas as pd
import joblib
import gdown
# groq is imported inside call_groq() — install with: pip install groq


# ════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════

REFERENCE_DATE = pd.Timestamp("2020-01-01")   # same as NB02

MEMBERSHIP_RANK = {
    "No Membership": 0, "Basic Membership": 1, "Silver Membership": 2,
    "Gold Membership": 3, "Premium Membership": 4, "Platinum Membership": 5,
}
NEGATIVE_FB = {"Poor Website", "Poor Product Quality",
               "Poor Customer Service", "Too many ads"}
POSITIVE_FB = {"Products always in Stock", "Quality Customer Care",
               "User Friendly Website", "Reasonable Price"}

RISK_LABELS = {1: "Minimal", 2: "Low", 3: "Moderate", 4: "High", 5: "Critical"}

# ── NB03 encoding maps ────────────────────────────────────────
# LabelEncoder fits alphabetically on the unique values seen in training.
# Hard-coded here so we don't need the saved encoder objects.

TENURE_BUCKET_ENC = {
    "2-3_years": 0, "3-4_years": 1, "4-5_years": 2,
    "5+_years": 3,  "unknown": 4,
}
VISIT_PERIOD_ENC = {
    "afternoon": 0, "evening": 1, "morning": 2, "night": 3, "unknown": 4,
}
TXN_BUCKET_ENC = {
    "high": 0, "low": 1, "mid": 2, "premium": 3,
}
FEEDBACK_ENC = {
    "No reason specified":       0,
    "Poor Customer Service":     1,
    "Poor Product Quality":      2,
    "Poor Website":              3,
    "Products always in Stock":  4,
    "Quality Customer Care":     5,
    "Reasonable Price":          6,
    "Too many ads":              7,
    "User Friendly Website":     8,
}

# ── NB03 OHE columns (get_dummies, drop_first=True) ──────────
# These 13 raw columns are one-hot encoded.
# feedback_sentiment is dropped BEFORE get_dummies runs,
# so it never appears here.
OHE_COLS = [
    "gender", "region_category", "membership_category",
    "joined_through_referral", "preferred_offer_types",
    "medium_of_operation", "internet_option",
    "used_special_discount", "offer_application_preference",
    "past_complaint", "complaint_status",
    "RFM_segment",
    # feedback_sentiment intentionally excluded — dropped before OHE in NB03
]


# ════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING  (NB02 mirror)
# ════════════════════════════════════════════════════════════

def _tenure_bucket(days):
    if pd.isna(days):  return "unknown"
    if days < 1095:    return "2-3_years"
    if days < 1460:    return "3-4_years"
    if days < 1825:    return "4-5_years"
    return "5+_years"

def _visit_period(hour):
    if pd.isna(hour):   return "unknown"
    if hour < 5:        return "night"
    if hour < 12:       return "morning"
    if hour < 16:       return "afternoon"
    if hour < 21:       return "evening"
    return "night"

def _rfm_segment(score):
    if score >= 13: return "Champions"
    if score >= 10: return "Loyal"
    if score >= 7:  return "At_Risk"
    return "Lost"

def _txn_bucket(v):
    """Approximate NB02 qcut(q=4) thresholds from training data."""
    if v < 13000:  return "low"
    if v < 26000:  return "mid"
    if v < 50000:  return "high"
    return "premium"


def compute_all_features(raw: dict) -> dict:
    """
    Takes raw user inputs and returns a flat dict with ALL features NB02 produces.
    Also derives tenure from joining_date and visit_period from last_visit_time
    so neither field appears in the UI.
    """
    f = dict(raw)

    # ── Date / Tenure ────────────────────────────────────────
    jd = pd.to_datetime(f.pop("joining_date"), errors="coerce")
    f["tenure_days"]     = int((REFERENCE_DATE - jd).days) if not pd.isna(jd) else 800
    f["tenure_bucket"]   = _tenure_bucket(f["tenure_days"])
    f["joining_year"]    = jd.year    if not pd.isna(jd) else 2017
    f["joining_month"]   = jd.month   if not pd.isna(jd) else 6
    f["joining_quarter"] = jd.quarter if not pd.isna(jd) else 2

    # ── Last Visit Time ──────────────────────────────────────
    lvt = str(f.pop("last_visit_time", "12:00"))
    try:
        hour = int(lvt.split(":")[0])
    except Exception:
        hour = 12
    f["last_visit_hour"]   = hour
    f["last_visit_period"] = _visit_period(hour)

    # ── Engagement ───────────────────────────────────────────
    f["is_dormant"]       = int(f["days_since_last_login"] > 20)
    f["recency_decay"]    = round(np.exp(-f["days_since_last_login"] / 30), 4)
    f["login_freq_score"] = round(1 / (f["avg_frequency_login_days"] + 1), 5)
    f["high_freq_low_time"] = int(
        f["avg_frequency_login_days"] > 16 and f["avg_time_spent"] < 500
    )
    f["engagement_score"] = round(
        (min(f["avg_time_spent"] / 1000, 1) +
         f["login_freq_score"] + f["recency_decay"]) / 3, 4
    )

    # ── Membership ───────────────────────────────────────────
    f["membership_rank"]  = MEMBERSHIP_RANK.get(f["membership_category"], 0)
    f["is_premium_member"] = int(f["membership_rank"] >= 4)
    f["uses_offers"]      = int(f["preferred_offer_types"] != "Without Offers")

    # ── Transaction & Wallet ─────────────────────────────────
    f["points_per_txn"]  = round(f["points_in_wallet"] / (f["avg_transaction_value"] + 1), 5)
    f["log_transaction"] = round(np.log1p(f["avg_transaction_value"]), 5)

    # NB02 uses dataset medians for high_value_low_loyalty
    # Approximate medians from training set
    median_txn    = 26000
    median_points = 700
    f["high_value_low_loyalty"] = int(
        f["avg_transaction_value"] > median_txn and
        f["points_in_wallet"] < median_points
    )
    f["wallet_per_day"] = round(f["points_in_wallet"] / (f["tenure_days"] + 1), 5)
    f["txn_per_day"]    = round(f["avg_transaction_value"] / (f["tenure_days"] + 1), 5)
    f["txn_value_bucket"] = _txn_bucket(f["avg_transaction_value"])

    # ── Feedback & Complaints ────────────────────────────────
    fb = f.get("feedback", "No reason specified")
    f["is_negative_feedback"] = int(fb in NEGATIVE_FB)
    if fb in POSITIVE_FB:   f["feedback_sentiment"] = "positive"
    elif fb in NEGATIVE_FB: f["feedback_sentiment"] = "negative"
    else:                   f["feedback_sentiment"] = "neutral"
    f["complaint_feedback_match"] = int(
        f["past_complaint"] == "Yes" and f["is_negative_feedback"] == 1
    )

    # ── Referral flag ────────────────────────────────────────
    f["is_referred"] = int(f["joined_through_referral"] == "Yes")

    # ── RFM ──────────────────────────────────────────────────
    r  = max(1, min(5, 6 - round(f["days_since_last_login"] / 6)))
    fq = max(1, min(5, round(5 - max(f["avg_frequency_login_days"], 0.01) / 15)))
    m  = max(1, min(5, round(f["avg_transaction_value"] / 25000)))
    f["R_score"]     = r
    f["F_score"]     = fq
    f["M_score"]     = m
    f["RFM_score"]   = r + fq + m
    f["RFM_segment"] = _rfm_segment(f["RFM_score"])

    return f


# ════════════════════════════════════════════════════════════
# 2. MODEL PREDICTION  (exact NB03 encoding)
# ════════════════════════════════════════════════════════════



def load_models(models_dir: str = "../models"):
    """Load the 3 saved NB03 models and feature column list."""

    rf_path = os.path.join(models_dir, "rf_model.pkl")

    # Download rf model only if missing
    if not os.path.exists(rf_path):
        os.makedirs(models_dir, exist_ok=True)
        gdown.download(
            "https://drive.google.com/uc?id=1WWI4CFn3qyd38Te0LdYP1X1w3ibNfJN9",
            rf_path,
            quiet=False
        )

    xgb  = joblib.load(os.path.join(models_dir, "xgb_model.pkl"))
    lgbm = joblib.load(os.path.join(models_dir, "lgbm_model.pkl"))
    rf   = joblib.load(rf_path)
    cols = joblib.load(os.path.join(models_dir, "feature_cols.pkl"))

    return xgb, lgbm, rf, cols

def _encode_for_model(features: dict) -> pd.DataFrame:
    """
    Apply NB03's exact encoding pipeline to a single feature dict.

    Steps (in NB03 order):
      1. Drop cols that NB03 drops before encoding
      2. Apply LabelEncoder mappings to 4 ordinal cols
      3. get_dummies on 13 nominal cols (drop_first=True)
    """
    # Work on a copy; exclude model target and RFM sub-scores
    DROP_BEFORE_ENCODE = {
        "churn_risk_score",
        "R_score", "F_score", "M_score",
        # NB03 drops these before any encoding:
        "is_negative_feedback",
        "feedback_sentiment",
        "membership_rank",
        "is_premium_member",
    }
    row = {k: v for k, v in features.items() if k not in DROP_BEFORE_ENCODE}

    # ── Step A: Label-encode 4 ordinal cols ──────────────────
    row["tenure_bucket"]      = TENURE_BUCKET_ENC.get(row.get("tenure_bucket", "unknown"), 4)
    row["last_visit_period"]  = VISIT_PERIOD_ENC.get(row.get("last_visit_period", "unknown"), 4)
    row["txn_value_bucket"]   = TXN_BUCKET_ENC.get(row.get("txn_value_bucket", "low"), 1)
    row["feedback"]           = FEEDBACK_ENC.get(row.get("feedback", "No reason specified"), 0)

    # ── Step B: OHE nominal cols ─────────────────────────────
    df = pd.DataFrame([row])
    present = [c for c in OHE_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=present, drop_first=True, dtype=int)

    return df


def predict_churn(features: dict, xgb, lgbm, rf,
                  feature_cols: list) -> tuple[int, list]:
    """
    Encode and predict using the NB03 ensemble.
    Returns (churn_score 1–5, list of 5 class probabilities).

    POST-HOC HIGH-RISK CORRECTION
    ──────────────────────────────
    From NB03 confusion matrix, Score 4 recall = 50%:
    the model systematically misclassifies true Score-4 customers
    as Score-3 because XGBoost (no class_weight) is biased toward
    the majority class (Score 3 = 29.1% of training data).

    Fix: if P(score=4) + P(score=5) > P(score=3), the customer's
    combined high-risk signal is stronger than moderate-risk.
    In that case, use argmax over [P(4), P(5)] only.

    This is grounded in the training data — it does NOT change
    probabilities, only the decision boundary for scores 4 vs 3.
    """
    df = _encode_for_model(features)
    df = df.reindex(columns=feature_cols, fill_value=0)

    # Soft voting: XGB 45% + LGBM 45% + RF 10%
    p_xgb  = xgb.predict_proba(df)[0]
    p_lgbm = lgbm.predict_proba(df)[0]
    p_rf   = rf.predict_proba(df)[0]
    proba  = 0.45 * p_xgb + 0.45 * p_lgbm + 0.10 * p_rf

    # Raw argmax prediction (0-indexed classes → 1-5 scores)
    raw_score = int(np.argmax(proba)) + 1

    # ── High-risk correction ──────────────────────────────────
    # proba indices: 0=Score1, 1=Score2, 2=Score3, 3=Score4, 4=Score5
    p_moderate   = proba[2]           # P(Score 3)
    p_high       = proba[3]           # P(Score 4)
    p_critical   = proba[4]           # P(Score 5)
    p_high_risk  = p_high + p_critical  # combined high-risk probability

    if raw_score == 3 and p_high_risk > p_moderate:
        # The combined signal for 4+5 is stronger than 3
        # Predict whichever of Score 4 or Score 5 has higher probability
        score = 4 if p_high >= p_critical else 5
    else:
        score = raw_score

    return score, proba.tolist()


# ════════════════════════════════════════════════════════════
# 3. COMPACT PROMPT  (~300 tokens)
# ════════════════════════════════════════════════════════════

def build_compact_prompt(f: dict, score: int, proba: list,
                         top_shap: str | None) -> str:
    risk = RISK_LABELS.get(score, "Unknown")
    conf = round(proba[score - 1] * 100, 1)

    flags = []
    if f.get("is_dormant"):                flags.append(f"dormant ({f['days_since_last_login']}d since login)")
    if f.get("complaint_feedback_match"):  flags.append("complaint UNSOLVED + negative feedback")
    elif f.get("past_complaint") == "Yes": flags.append(f"complaint filed ({f.get('complaint_status','')})")
    elif f.get("is_negative_feedback"):    flags.append(f"negative feedback: '{f.get('feedback','')}'")
    if f.get("high_value_low_loyalty"):    flags.append("high spender but low loyalty points")
    if f.get("high_freq_low_time"):        flags.append("frequent logins but very short sessions")
    flags_str = " | ".join(flags) if flags else "none"

    shap_line = f"Top SHAP driver: {top_shap}" if top_shap else ""

    return f"""You are a customer retention strategist.
ML ensemble predicted churn risk {score}/5 ({risk}, {conf}% confidence).

PROFILE:
- Age {f['age']}, {f['gender']}, {f['region_category']}, {f['membership_category']} (rank {f['membership_rank']}/5)
- Tenure: {f['tenure_days']}d [{f['tenure_bucket']}] | RFM: {f['RFM_segment']} (R{f['R_score']} F{f['F_score']} M{f['M_score']})
- Engagement: {f['engagement_score']:.2f}/1.0 | Dormant: {'Yes' if f['is_dormant'] else 'No'}
- Avg txn: Rs{f['avg_transaction_value']:,.0f} | Wallet: {f['points_in_wallet']:.0f}pts | {f['txn_value_bucket']} spender
- Offers: {f['preferred_offer_types']} | Used discount: {f['used_special_discount']}
- Feedback: "{f.get('feedback','')}" ({f['feedback_sentiment']}) | Complaint: {f['past_complaint']} / {f.get('complaint_status','')}
- Channel: {f['medium_of_operation']} + {f['internet_option']}
- Red flags: {flags_str}
{shap_line}

Respond ONLY with valid JSON, no markdown fences:
{{
  "urgency": "<Immediate|This Week|This Month>",
  "diagnosis": "<1-sentence root cause>",
  "risk_factors": ["<signal 1>", "<signal 2>", "<signal 3>"],
  "strategies": [
    {{"title":"","channel":"<Email|SMS|Push|In-App|Call>","timing":"","action":"","message_hook":"","impact":""}},
    {{"title":"","channel":"","timing":"","action":"","message_hook":"","impact":""}},
    {{"title":"","channel":"","timing":"","action":"","message_hook":"","impact":""}}
  ],
  "quick_wins": ["<today action 1>", "<today action 2>"],
  "avoid": ["<mistake specific to this customer>"],
  "kpis": ["<KPI 1>", "<KPI 2>", "<KPI 3>"],
  "retention_probability": "<High|Medium|Low>",
  "retention_reasoning": "<1-sentence reasoning>"
}}
Rules: 3 strategies, 3 different channels. Every field must reference actual data above. message_hook must be personalised."""


# ════════════════════════════════════════════════════════════
# 4. GROQ API CALL  (llama-3.1-8b-instant — free, ~1-2 sec)
# ════════════════════════════════════════════════════════════
#
# Groq runs LLaMA 3.1 8B on custom hardware — it is FREE and
# ~15x faster than Gemini free tier, with 14,400 req/day quota.
#
# Setup (2 minutes, no billing needed):
#   1. Go to https://console.groq.com
#   2. Sign up with Google
#   3. API Keys → Create Key → copy it
#   4. Paste in the sidebar when the app loads
#
# Install:
#   pip install groq
# ════════════════════════════════════════════════════════════

GROQ_MODEL = "llama-3.3-8b-instant"


def call_groq(prompt: str, api_key: str) -> dict:
    """
    Call Groq API and return parsed JSON retention strategy.

    Parameters
    ----------
    prompt  : compact retention strategy prompt (~300 tokens)
    api_key : Groq API key from console.groq.com (free, no billing)

    Returns
    -------
    dict  — parsed JSON from the model response

    Raises
    ------
    json.JSONDecodeError  if model returns malformed JSON (very rare)
    Exception             on API/network errors
    """
    from groq import Groq

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a customer retention strategist. "
                    "Always respond with valid JSON only — "
                    "no markdown fences, no explanation, no preamble."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.65,
        max_tokens=900,
        response_format={"type": "json_object"},  # forces valid JSON output
    )

    raw = response.choices[0].message.content.strip()

    # Strip any accidental fences (shouldn't happen with json_object mode)
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```\s*$",       "", raw, flags=re.MULTILINE)

    return json.loads(raw.strip())


# 5. SHAP LOOKUP
# ════════════════════════════════════════════════════════════

def lookup_top_shap(score: int,
                    path: str = "../data/shap_values.csv") -> str | None:
    if not os.path.exists(path):
        return None
    try:
        df  = pd.read_csv(path)
        sub = df[df["predicted_score"] == score]
        return sub["top_shap_feature"].value_counts().idxmax() if not sub.empty else None
    except Exception:
        return None


# ════════════════════════════════════════════════════════════
# 6. UTILITY
# ════════════════════════════════════════════════════════════

def risk_label(score: int) -> str:
    return RISK_LABELS.get(score, "Unknown")
