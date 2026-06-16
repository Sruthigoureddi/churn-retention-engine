# ============================================================
# 06_app.py  ·  Streamlit UI  ·  Churn Retention Engine
# ============================================================
# Run:  streamlit run 06_app.py
#
# pip install streamlit groq pandas python-dotenv
#       scikit-learn xgboost lightgbm joblib
#
# API KEY SETUP (.env file — keeps your key out of code):
#   1. In this same folder, create a file named exactly  .env
#   2. Inside it, write one line:
#        GROQ_API_KEY=gsk_your_actual_key_here
#   3. Save. That's it — this script loads it automatically.
#
#   Get your FREE Groq key (no billing) at:
#   https://console.groq.com → Sign up → API Keys → Create Key
#   Free tier: 30 req/min · 14,400 req/day
#
#   ⚠️ Never commit .env to GitHub — add it to .gitignore
# ============================================================

import os, json
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

load_dotenv()   # reads .env in this folder and loads it into os.environ

from retention_engine import (
    compute_all_features,
    load_models,
    predict_churn,
    build_compact_prompt,
    call_groq,
    lookup_top_shap,
    risk_label,
    MEMBERSHIP_RANK,
    GROQ_MODEL,
)



# ════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Churn Retention Engine",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ════════════════════════════════════════════════════════════
# GLOBAL CSS  — professional gradient theme
# ════════════════════════════════════════════════════════════

st.markdown("""
<style>
  /* ── Base ── */
  [data-testid="stAppViewContainer"] {
      background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
      min-height: 100vh;
  }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
      border-right: 1px solid rgba(99,102,241,0.3);
  }

  /* ── Main heading ── */
  .hero-title {
      font-size: 2.4rem; font-weight: 800; letter-spacing: -0.5px;
      background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin-bottom: 0;
  }
  .hero-sub {
      font-size: 0.9rem; color: #94a3b8; margin-top: 4px;
  }

  /* ── Section card ── */
  .glass-card {
      background: rgba(255,255,255,0.05);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 14px;
      padding: 1.2rem 1.4rem;
      margin-bottom: 1rem;
      backdrop-filter: blur(10px);
  }
  .section-label {
      font-size: 0.7rem; font-weight: 700; letter-spacing: 1.5px;
      text-transform: uppercase; color: #a78bfa; margin-bottom: 0.6rem;
  }

  /* ── Risk badges ── */
  .badge {
      display: inline-block; padding: 5px 16px;
      border-radius: 20px; font-weight: 700; font-size: 13px;
  }
  .b1, .b2 { background:#052e16; color:#4ade80; border:1px solid #166534; }
  .b3       { background:#172554; color:#60a5fa; border:1px solid #1d4ed8; }
  .b4       { background:#431407; color:#fb923c; border:1px solid #c2410c; }
  .b5       { background:#450a0a; color:#f87171; border:1px solid #b91c1c; }

  /* ── Probability pill ── */
  .prob-high   { background:#052e16; color:#4ade80; border:1px solid #166534;
                 display:inline-block; padding:3px 14px; border-radius:12px; font-size:13px; }
  .prob-medium { background:#1c1917; color:#fbbf24; border:1px solid #92400e;
                 display:inline-block; padding:3px 14px; border-radius:12px; font-size:13px; }
  .prob-low    { background:#450a0a; color:#f87171; border:1px solid #b91c1c;
                 display:inline-block; padding:3px 14px; border-radius:12px; font-size:13px; }

  /* ── Strategy card ── */
  .strat-card {
      background: rgba(99,102,241,0.08);
      border: 1px solid rgba(99,102,241,0.25);
      border-radius: 12px;
      padding: 1rem 1.2rem;
      margin-bottom: 0.7rem;
  }
  .strat-title { font-size: 14px; font-weight: 700; color: #a78bfa; margin: 0 0 6px; }
  .strat-body  { font-size: 13px; color: #e2e8f0; line-height: 1.6; }
  .hook-box {
      background: rgba(96,165,250,0.1);
      border-left: 3px solid #60a5fa;
      border-radius: 0 8px 8px 0;
      padding: 8px 12px;
      margin-top: 8px;
      font-size: 13px; color: #bae6fd; font-style: italic;
  }

  /* ── Signal pill ── */
  .sig-pill {
      display: inline-block; background: rgba(248,113,113,0.15);
      border: 1px solid rgba(248,113,113,0.3);
      border-radius: 20px; padding: 3px 12px;
      font-size: 12px; color: #fca5a5; margin: 3px;
  }
  /* ── KPI pill ── */
  .kpi-pill {
      display: inline-block; background: rgba(52,211,153,0.1);
      border: 1px solid rgba(52,211,153,0.25);
      border-radius: 20px; padding: 3px 12px;
      font-size: 12px; color: #6ee7b7; margin: 3px;
  }

  /* ── Form labels ── */
  label, .stSelectbox label, .stNumberInput label,
  .stDateInput label, .stTimeInput label, .stTextInput label {
      color: #cbd5e1 !important; font-size: 13px !important;
  }

  /* ── Divider ── */
  hr { border-color: rgba(255,255,255,0.08) !important; }

  /* ── Metric box ── */
  [data-testid="stMetric"] {
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 10px;
      padding: 0.6rem 0.8rem;
  }
  [data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 12px !important; }
  [data-testid="stMetricValue"] { color: #f1f5f9 !important; }

  /* ── Confidence bar ── */
  .conf-wrap { background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; }
  .conf-fill { height: 8px; border-radius: 6px;
               background: linear-gradient(90deg, #6366f1, #8b5cf6); }

  /* ── Tab styling ── */
  .stTabs [data-baseweb="tab-list"] {
      background: rgba(255,255,255,0.04);
      border-radius: 10px; gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
      color: #94a3b8 !important; border-radius: 8px !important;
      font-size: 13px;
  }
  .stTabs [aria-selected="true"] {
      background: rgba(99,102,241,0.25) !important;
      color: #a78bfa !important;
  }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════

def risk_badge(score: int) -> str:
    cls = {1:"b1",2:"b2",3:"b3",4:"b4",5:"b5"}.get(score,"b3")
    icons = {1:"🟢",2:"🟡",3:"🔵",4:"🟠",5:"🔴"}
    return (f'<span class="badge {cls}">{icons.get(score,"")} '
            f'Score {score} — {risk_label(score)} Risk</span>')

def prob_badge(level: str) -> str:
    cls = {"High":"prob-high","Medium":"prob-medium","Low":"prob-low"}.get(level,"prob-medium")
    icons = {"High":"▲","Medium":"◆","Low":"▼"}
    return f'<span class="{cls}">{icons.get(level,"")} {level} Retention Chance</span>'

def conf_bar(pct: float) -> str:
    return (f'<div class="conf-wrap"><div class="conf-fill" '
            f'style="width:{pct:.0f}%"></div></div>'
            f'<small style="color:#94a3b8;">{pct:.1f}% model confidence</small>')

def render_result(result: dict, score: int, proba: list):
    """Render the full AI strategy card."""

    conf_pct = proba[score - 1] * 100

    # ── Header ───────────────────────────────────────────────
    st.markdown(
        f'<div style="margin-bottom:1rem;">'
        f'{risk_badge(score)}&nbsp;&nbsp;'
        f'{prob_badge(result.get("retention_probability","Medium"))}'
        f'</div>',
        unsafe_allow_html=True
    )
    st.markdown(conf_bar(conf_pct), unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Top row metrics ──────────────────────────────────────
    mc1, mc2, mc3 = st.columns(3)
    urgency = result.get("urgency", "—")
    urgency_icon = {"Immediate":"🔴","This Week":"🟡","This Month":"🟢"}.get(urgency,"⚪")
    mc1.metric("Urgency", f"{urgency_icon} {urgency}")
    mc2.metric("Retention Prob.", result.get("retention_probability","—"))
    mc3.metric("Churn Score", f"{score} / 5")

    # ── Diagnosis ────────────────────────────────────────────
    diag = result.get("diagnosis","")
    if diag:
        st.markdown(
            f'<div class="glass-card" style="border-left:3px solid #f87171;">'
            f'<div class="section-label">🔍 Root Cause</div>'
            f'<div style="color:#f1f5f9;font-size:14px;">{diag}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    # ── Risk Factors ─────────────────────────────────────────
    risks = result.get("risk_factors",[])
    if risks:
        pills = "".join(f'<span class="sig-pill">⚠ {r}</span>' for r in risks)
        st.markdown(
            f'<div class="glass-card"><div class="section-label">Key Risk Signals</div>{pills}</div>',
            unsafe_allow_html=True
        )

    # ── 3 Strategies ─────────────────────────────────────────
    strategies = result.get("strategies",[])
    if strategies:
        st.markdown('<div class="section-label" style="margin-top:1rem;margin-bottom:0.5rem;">📋 Retention Strategies</div>', unsafe_allow_html=True)
        ch_icon = {"Email":"📧","SMS":"💬","Push":"🔔","In-App":"📱","Call":"📞","Chatbot":"🤖"}
        cols = st.columns(len(strategies))
        for col, s in zip(cols, strategies):
            ch   = s.get("channel","")
            icon = ch_icon.get(ch,"📌")
            with col:
                st.markdown(
                    f'<div class="strat-card">'
                    f'<div class="strat-title">{icon} {s.get("title","")}</div>'
                    f'<div class="strat-body">'
                    f'<b style="color:#94a3b8;">Channel:</b> {ch}<br>'
                    f'<b style="color:#94a3b8;">Timing:</b> {s.get("timing","")}<br>'
                    f'<b style="color:#94a3b8;">Action:</b> {s.get("action","")}<br>'
                    f'<b style="color:#94a3b8;">Impact:</b> {s.get("impact","")}'
                    f'</div>'
                    f'<div class="hook-box">💬 "{s.get("message_hook","")}"</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    # ── Quick wins & Avoid ────────────────────────────────────
    qa1, qa2 = st.columns(2)
    with qa1:
        qws = result.get("quick_wins",[])
        if qws:
            items = "".join(f'<li style="color:#e2e8f0;font-size:13px;margin-bottom:4px;">{q}</li>' for q in qws)
            st.markdown(
                f'<div class="glass-card"><div class="section-label">⚡ Quick Wins (Do Today)</div><ul style="margin:0;padding-left:1.2rem;">{items}</ul></div>',
                unsafe_allow_html=True
            )
    with qa2:
        avoids = result.get("avoid",[])
        if avoids:
            items = "".join(f'<li style="color:#fca5a5;font-size:13px;margin-bottom:4px;">{a}</li>' for a in avoids)
            st.markdown(
                f'<div class="glass-card"><div class="section-label">🚫 Avoid These Mistakes</div><ul style="margin:0;padding-left:1.2rem;">{items}</ul></div>',
                unsafe_allow_html=True
            )

    # ── KPIs ─────────────────────────────────────────────────
    kpis = result.get("kpis",[])
    if kpis:
        pills = "".join(f'<span class="kpi-pill">📈 {k}</span>' for k in kpis)
        st.markdown(
            f'<div class="glass-card"><div class="section-label">📊 Track These KPIs</div>{pills}</div>',
            unsafe_allow_html=True
        )

    # ── Reasoning caption ─────────────────────────────────────
    reasoning = result.get("retention_reasoning","")
    if reasoning:
        st.caption(f"💡 {reasoning}")


# ════════════════════════════════════════════════════════════
# CONFIG  — Groq API key (read from environment variable)
# ════════════════════════════════════════════════════════════
# This line NEVER stores your key in code. It reads from an
# environment variable named GROQ_API_KEY that you set in your
# terminal before running the app. See setup instructions below.
#
# Get a free key (2 min, no billing) at: https://console.groq.com
#   → Sign up with Google → API Keys → Create Key
# ════════════════════════════════════════════════════════════

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODELS_DIR   = "../models"   # folder with xgb_model.pkl, lgbm_model.pkl, etc.



# ════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════

st.markdown("""
<div style="padding: 1.5rem 0 1rem;">
  <div class="hero-title">🎯 Churn Retention Engine</div>
  
</div>
""", unsafe_allow_html=True)

if not GROQ_API_KEY:
    st.warning(
        "⚠️ GROQ_API_KEY not found. Create a file named `.env` in the same "
        "folder as `06_app.py`, and add this one line inside it:\n\n"
        "`GROQ_API_KEY=gsk_your_actual_key_here`\n\n"
        "Get a free key at [console.groq.com](https://console.groq.com) "
        "(Sign up → API Keys → Create Key), then restart the app."
    )

# ════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════

tab1, tab2 = st.tabs(["  🧑  Single Customer Analysis  ", "  📋  Batch Analysis  "])


# ════════════════════════════════════════════════════════════
# TAB 1 — SINGLE CUSTOMER
# ════════════════════════════════════════════════════════════

with tab1:

    # ── Session state ────────────────────────────────────────
    if "churn_score"  not in st.session_state: st.session_state.churn_score  = None
    if "churn_proba"  not in st.session_state: st.session_state.churn_proba  = None
    if "features_all" not in st.session_state: st.session_state.features_all = None
    if "ai_result"    not in st.session_state: st.session_state.ai_result    = None

    st.markdown('<div class="section-label" style="margin-bottom:0.3rem;">Enter Customer Details</div>', unsafe_allow_html=True)

    # ── Form ─────────────────────────────────────────────────
    with st.form("customer_form", clear_on_submit=False):

        # Demographics
        st.markdown('<div class="section-label">Demographics</div>', unsafe_allow_html=True)
        dc1, dc2, dc3 = st.columns(3)
        age    = dc1.number_input("Age", 18, 90, 35)
        gender = dc2.selectbox("Gender", ["M", "F", "Unknown"])
        region = dc3.selectbox("Region Category", ["City", "Town", "Village"])

        # Membership (NO tenure fields — computed from joining_date)
        st.markdown('<div class="section-label">Membership</div>', unsafe_allow_html=True)
        mc1, mc2, mc3 = st.columns(3)
        membership = mc1.selectbox("Membership Category", list(MEMBERSHIP_RANK.keys()))
        joining_date = mc2.date_input(
            "Joining Date",
            value=pd.Timestamp("2017-06-15"),
            min_value=pd.Timestamp("2013-01-01"),
            max_value=pd.Timestamp("2020-01-01"),
            help="Used to compute tenure automatically (same as NB02 logic)"
        )
        referral = mc3.selectbox("Joined Through Referral", ["No", "Yes"])

        # Engagement
        st.markdown('<div class="section-label">Engagement</div>', unsafe_allow_html=True)
        ec1, ec2, ec3 = st.columns(3)
        days_since  = ec1.number_input("Days Since Last Login", 0, 30, 10)
        avg_time    = ec2.number_input("Avg Time Spent (mins)", 0.0, 3000.0, 450.0, step=10.0)
        avg_freq    = ec3.number_input("Avg Login Frequency (days between logins)", 0.0, 100.0, 12.0, step=0.5)
        last_visit  = st.text_input("Last Visit Time (HH:MM)", value="14:30",
                                     help="Time of last visit — used to compute visit period")

        # Transactions
        st.markdown('<div class="section-label">Transactions & Loyalty</div>', unsafe_allow_html=True)
        tc1, tc2, tc3 = st.columns(3)
        avg_txn    = tc1.number_input("Avg Transaction Value (₹)", 0.0, 150000.0, 28000.0, step=500.0)
        points     = tc2.number_input("Points in Wallet", 0.0, 2000.0, 750.0, step=10.0)
        offer_type = tc3.selectbox("Preferred Offer Types",
                                   ["Credit/Debit Card Offers", "Gift Vouchers/Coupons", "Without Offers"])
        oc1, oc2, oc3 = st.columns(3)
        special_disc = oc1.selectbox("Used Special Discount", ["No", "Yes"])
        offer_pref   = oc2.selectbox("Offer Application Preference", ["No", "Yes"])
        internet     = oc3.selectbox("Internet Option", ["Wi-Fi", "Mobile_Data", "Fiber_Optic"])
        medium = st.selectbox("Medium of Operation", ["Desktop", "Smartphone", "Both"])

        # Satisfaction
        st.markdown('<div class="section-label">Satisfaction & Complaints</div>', unsafe_allow_html=True)
        sc1, sc2 = st.columns(2)
        past_complaint = sc1.selectbox("Past Complaint", ["No", "Yes"])
        complaint_status = sc1.selectbox("Complaint Status",
            ["Not Applicable","Solved","Solved in Follow-up","Unsolved","No Information Available"])
        feedback = sc2.selectbox("Last Feedback", [
            "Products always in Stock", "Quality Customer Care",
            "User Friendly Website",   "Reasonable Price",
            "Poor Website",            "Poor Product Quality",
            "Poor Customer Service",   "Too many ads",
            "No reason specified",
        ])

        # Two buttons side by side
        st.markdown("<br>", unsafe_allow_html=True)
        btn1, btn2 = st.columns(2)
        predict_btn  = btn1.form_submit_button("🔮  Predict Churn Risk Score",  use_container_width=True)
        strategy_btn = btn2.form_submit_button("✨  Generate Retention Strategy", use_container_width=True)

    # ── Collect raw inputs ───────────────────────────────────
    raw_inputs = {
        "age": age, "gender": gender, "region_category": region,
        "membership_category": membership,
        "joining_date": str(joining_date),       # NB02 computes tenure from this
        "joined_through_referral": referral,
        "days_since_last_login": days_since,
        "avg_time_spent": avg_time,
        "avg_frequency_login_days": avg_freq,
        "last_visit_time": last_visit,           # NB02 computes last_visit_period
        "avg_transaction_value": avg_txn,
        "points_in_wallet": points,
        "preferred_offer_types": offer_type,
        "used_special_discount": special_disc,
        "offer_application_preference": offer_pref,
        "internet_option": internet,
        "medium_of_operation": medium,
        "past_complaint": past_complaint,
        "complaint_status": complaint_status,
        "feedback": feedback,
    }

    # ── PREDICT button ───────────────────────────────────────
    if predict_btn:
        if not os.path.exists(os.path.join(MODELS_DIR, "xgb_model.pkl")):
            st.error(f"❌ Models not found in `{MODELS_DIR}`. Run NB03 first.")
        else:
            with st.spinner("Loading models & predicting..."):
                try:
                    features = compute_all_features(raw_inputs.copy())
                    xgb_m, lgbm_m, rf_m, feat_cols = load_models(MODELS_DIR)
                    score, proba = predict_churn(features, xgb_m, lgbm_m, rf_m, feat_cols)

                    # Compute raw argmax score before correction (for display only)
                    raw_score = int(
                        __import__("numpy").argmax(proba)
                    ) + 1

                    st.session_state.churn_score  = score
                    st.session_state.raw_score    = raw_score
                    st.session_state.churn_proba  = proba
                    st.session_state.features_all = features
                    st.session_state.ai_result    = None

                except Exception as e:
                    st.error(f"Prediction error: {e}")

    # ── Show prediction result ────────────────────────────────
    if st.session_state.churn_score is not None:
        score     = st.session_state.churn_score
        raw_score = st.session_state.get("raw_score", score)
        proba     = st.session_state.churn_proba
        conf      = proba[score - 1] * 100

        # Combined high-risk probability for display
        p_high_risk = (proba[3] + proba[4]) * 100
        corrected   = (score != raw_score)

        st.markdown("---")
        st.markdown('<div class="section-label">Prediction Result</div>', unsafe_allow_html=True)

        pr1, pr2, pr3, pr4, pr5 = st.columns(5)
        labels = ["Minimal","Low","Moderate","High","Critical"]
        colors = ["#4ade80","#a3e635","#fbbf24","#fb923c","#f87171"]
        for i, (col, label, color) in enumerate(zip([pr1,pr2,pr3,pr4,pr5], labels, colors)):
            p = proba[i] * 100
            # Highlight the final predicted score
            is_predicted = (i + 1 == score)
            # Show raw score with a subtle marker if correction happened
            is_raw_only  = corrected and (i + 1 == raw_score)
            border_style = (
                f"2px solid {color}" if is_predicted else
                "1px dashed rgba(255,255,255,0.2)" if is_raw_only else
                "1px solid rgba(255,255,255,0.08)"
            )
            col.markdown(
                f'<div style="text-align:center;background:rgba(255,255,255,{"0.08" if is_predicted else "0.03"});'
                f'border:{border_style};'
                f'border-radius:10px;padding:10px 4px;">'
                f'<div style="font-size:11px;color:#94a3b8;">{label}</div>'
                f'<div style="font-size:22px;font-weight:800;color:{color};">{p:.1f}%</div>'
                f'<div style="font-size:10px;color:#64748b;">Score {i+1}'
                f'{"  ✓" if is_predicted else ("  ←raw" if is_raw_only else "")}'
                f'</div></div>',
                unsafe_allow_html=True
            )

        # Final score badge + correction note
        badge_html = (
            f'{risk_badge(score)}&nbsp;&nbsp;'
            f'<span style="color:#94a3b8;font-size:13px;">'
            f'Combined high-risk probability: {p_high_risk:.1f}%</span>'
        )
        if corrected:
            badge_html += (
                f'&nbsp;&nbsp;<span style="background:rgba(251,146,60,0.15);'
                f'border:1px solid rgba(251,146,60,0.4);border-radius:6px;'
                f'padding:3px 10px;font-size:12px;color:#fb923c;">'
                f'⚡ High-risk correction applied '
                f'(raw argmax = Score {raw_score}, P(4)+P(5) = {p_high_risk:.1f}% > P(3) = {proba[2]*100:.1f}%)'
                f'</span>'
            )
        st.markdown(
            f'<div style="margin-top:1rem;">{badge_html}</div>',
            unsafe_allow_html=True
        )

        # Computed features summary (collapsed)
        with st.expander("🔍 View Computed Feature Summary", expanded=False):
            f = st.session_state.features_all
            ca, cb = st.columns(2)
            with ca:
                st.markdown(f"**Tenure Days:** `{f['tenure_days']}`  →  **Bucket:** `{f['tenure_bucket']}`")
                st.markdown(f"**Visit Period:** `{f['last_visit_period']}`")
                st.markdown(f"**RFM:** `{f['RFM_segment']}` (R{f['R_score']} F{f['F_score']} M{f['M_score']})")
                st.markdown(f"**Engagement Score:** `{f['engagement_score']}`")
            with cb:
                st.markdown(f"**Dormant:** `{'Yes ⚠️' if f['is_dormant'] else 'No ✓'}`")
                st.markdown(f"**Feedback Sentiment:** `{f['feedback_sentiment']}`")
                st.markdown(f"**High Value / Low Loyalty:** `{'Yes ⚠️' if f['high_value_low_loyalty'] else 'No'}`")
                st.markdown(f"**Complaint × Neg Feedback:** `{'Yes ⚠️' if f['complaint_feedback_match'] else 'No'}`")

    # ── STRATEGY button ──────────────────────────────────────
    if strategy_btn:
        if not GROQ_API_KEY:
            st.warning("Paste your Groq API key in the sidebar first. Get one free at console.groq.com")
        elif st.session_state.churn_score is None:
            st.warning("Click **Predict Churn Risk Score** first.")
        else:
            with st.spinner("⚡ Generating retention strategy"):
                try:
                    f     = st.session_state.features_all
                    score = st.session_state.churn_score
                    proba = st.session_state.churn_proba

                    shap_path = os.path.join(os.path.dirname(__file__), "../data/shap_values.csv")
                    top_shap  = lookup_top_shap(score, shap_path)

                    prompt = build_compact_prompt(f, score, proba, top_shap)
                    result = call_groq(prompt, GROQ_API_KEY)
                    st.session_state.ai_result = result

                except json.JSONDecodeError:
                    st.error("Malformed JSON from Groq. Try again.")
                except Exception as e:
                    st.error(f"Groq API error: {e}")

    # ── Show AI result ────────────────────────────────────────
    if st.session_state.ai_result:
        st.markdown("---")
        st.markdown('<div class="section-label">AI Retention Strategy</div>', unsafe_allow_html=True)
        render_result(
            st.session_state.ai_result,
            st.session_state.churn_score,
            st.session_state.churn_proba,
        )
        st.download_button(
            "⬇️  Download Strategy as JSON",
            data=json.dumps(st.session_state.ai_result, indent=2),
            file_name=f"retention_score{st.session_state.churn_score}.json",
            mime="application/json",
        )


# ════════════════════════════════════════════════════════════
# TAB 2 — BATCH
# ════════════════════════════════════════════════════════════

with tab2:
    st.markdown('<div class="section-label">Batch Retention Analysis</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload predictions CSV", type=["csv"])

    if uploaded:
        df_batch = pd.read_csv(uploaded)
        st.success(f"✅ Loaded **{len(df_batch)}** rows.")

        # ── Data quality check ────────────────────────────────
        # Flag non-numeric junk (e.g. literal "Error" strings) in
        # columns that must be numeric, so it's visible upfront
        # instead of failing deep inside batch processing.
        numeric_cols_expected = [
            "age", "days_since_last_login", "avg_time_spent",
            "avg_frequency_login_days", "avg_transaction_value",
            "points_in_wallet",
        ]
        dirty_cols = []
        for col in numeric_cols_expected:
            if col in df_batch.columns:
                bad = pd.to_numeric(df_batch[col], errors="coerce").isna() & df_batch[col].notna()
                if bad.any():
                    dirty_cols.append((col, int(bad.sum())))

        if dirty_cols:
            details = ", ".join(f"`{c}` ({n} rows)" for c, n in dirty_cols)
            st.warning(
                f"⚠️ Found non-numeric values in: {details}. "
                "These will automatically fall back to default values during analysis."
            )

        with st.expander("Preview", expanded=False):
            st.dataframe(df_batch.head(8), use_container_width=True)

        score_col = "ensemble_pred" if "ensemble_pred" in df_batch.columns else "churn_risk_score"
        high_risk = df_batch[df_batch[score_col] >= 4]

        col_a, col_b = st.columns(2)
        col_a.metric("Total Customers", len(df_batch))
        col_b.metric("High Risk (≥4)", len(high_risk), delta=f"{len(high_risk)/len(df_batch)*100:.1f}%")

        if len(high_risk) == 0:
            st.warning("No high-risk customers found.")
        else:
            n = st.slider("Customers to analyse", 1, min(10, len(high_risk)), 3,
                           help="Groq free tier: 30 req/min. Each takes ~1-2 sec.")

            if st.button("🚀 Run Batch Analysis", use_container_width=True):
                if not GROQ_API_KEY:
                    st.warning("Paste your Groq API key in the sidebar first.")
                else:
                    sample      = high_risk.sample(min(n, len(high_risk)), random_state=42)
                    all_results = []
                    prog        = st.progress(0, text="Starting…")

                    def safe_float(val, default):
                        """Convert to float, falling back to default on any
                        bad value (e.g. the string 'Error' left over from
                        dirty data in the CSV)."""
                        try:
                            return float(val)
                        except (ValueError, TypeError):
                            return default

                    def safe_int(val, default):
                        try:
                            return int(float(val))
                        except (ValueError, TypeError):
                            return default

                    for idx, (_, row) in enumerate(sample.iterrows()):
                        prog.progress(idx / n, text=f"Customer {idx+1} of {n} via Groq (~1-2 sec)…")
                        s = safe_int(row.get(score_col, 4), 4)

                        # Reconstruct raw dict from one-hot CSV
                        # safe_float/safe_int guard against dirty values like
                        # the literal string "Error" that can appear in
                        # uncleaned columns — falls back to a sane default.
                        raw = {
                            "age":                      safe_int(row.get("age", 35), 35),
                            "gender":                   "M" if row.get("gender_M", 0) else "F",
                            "region_category":          str(row.get("region_category", "City")),
                            "membership_category":      str(row.get("membership_category", "Basic Membership")),
                            "joining_date":             "2017-06-15",
                            "joined_through_referral":  "Yes" if row.get("joined_through_referral_Yes", 0) else "No",
                            "days_since_last_login":    safe_float(row.get("days_since_last_login", 10), 10),
                            "avg_time_spent":           safe_float(row.get("avg_time_spent", 400), 400),
                            "avg_frequency_login_days": safe_float(row.get("avg_frequency_login_days", 12), 12),
                            "last_visit_time":          "14:00",
                            "avg_transaction_value":    safe_float(row.get("avg_transaction_value", 25000), 25000),
                            "points_in_wallet":         safe_float(row.get("points_in_wallet", 700), 700),
                            "preferred_offer_types":    "Credit/Debit Card Offers",
                            "used_special_discount":    "Yes" if row.get("used_special_discount_Yes", 0) else "No",
                            "offer_application_preference": "Yes" if row.get("offer_application_preference_Yes", 0) else "No",
                            "internet_option":          "Wi-Fi",
                            "medium_of_operation":      "Desktop",
                            "past_complaint":           "Yes" if row.get("past_complaint_Yes", 0) else "No",
                            "complaint_status":         str(row.get("complaint_status", "Not Applicable")),
                            "feedback":                 str(row.get("feedback", "No reason specified")),
                        }
    
                        feats = compute_all_features(raw)
    
                        with st.expander(
                            f"Customer {idx+1}  ·  Score {s} ({risk_label(s)})  ·  RFM: {feats['RFM_segment']}",
                            expanded=True
                        ):
                            proba_dummy = [0.0] * 5
                            proba_dummy[s - 1] = 1.0
    
                            try:
                                prompt = build_compact_prompt(feats, s, proba_dummy, None)
                                result = call_groq(prompt, GROQ_API_KEY)
                                render_result(result, s, proba_dummy)
                                all_results.append({"customer_index": idx+1, **result})
                            except json.JSONDecodeError:
                                st.error("Malformed JSON — skipping this customer. Try re-running.")
                            except Exception as e:
                                st.error(f"Groq API error: {e}")
    
                    prog.progress(1.0, text="✅ Done!")
    
                    if all_results:
                        st.download_button(
                            "⬇️ Download All Strategies (JSON)",
                            data=json.dumps(all_results, indent=2),
                            file_name="batch_retention_strategies.json",
                            mime="application/json",
                        )
    else:
        st.markdown("""
<div class="glass-card">
<div class="section-label">Expected CSV columns</div>
<div style="color:#94a3b8;font-size:13px;line-height:1.9;">
<code style="background:rgba(99,102,241,0.15);border-radius:4px;padding:2px 6px;">ensemble_pred</code> — final churn score (1–5)<br>
<code style="background:rgba(99,102,241,0.15);border-radius:4px;padding:2px 6px;">age, days_since_last_login, avg_time_spent</code> — raw numeric<br>
<code style="background:rgba(99,102,241,0.15);border-radius:4px;padding:2px 6px;">avg_transaction_value, points_in_wallet</code> — transaction<br>
<code style="background:rgba(99,102,241,0.15);border-radius:4px;padding:2px 6px;">avg_frequency_login_days, tenure_days</code> — engagement<br>
<code style="background:rgba(99,102,241,0.15);border-radius:4px;padding:2px 6px;">past_complaint_Yes, used_special_discount_Yes</code> — one-hot<br><br>

</div>
</div>
""", unsafe_allow_html=True)