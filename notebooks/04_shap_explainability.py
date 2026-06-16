# ============================================================
# NOTEBOOK 4 — SHAP Explainability
# Run this AFTER notebook 03.
# Input:  data/train_features.csv
#         models/xgb_model.pkl
#         models/feature_cols.pkl
# Output: data/shap_global.png
#         data/shap_summary.png
#         data/shap_local.png
#         data/shap_values.csv
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split

print("=" * 60)
print("STEP 1: Loading model & dataset")
print("=" * 60)

df          = pd.read_csv('../data/train_features.csv')
xgb         = joblib.load('../models/xgb_model.pkl')
feature_cols= joblib.load('../models/feature_cols.pkl')

print(f"Dataset shape   : {df.shape}")
print(f"Saved features  : {len(feature_cols)}")

# ── Reproduce NB3 encoding exactly ───────────────────────────
print("\nReproducing NB3 encoding...")

drop_cols = ['churn_risk_score', 'R_score', 'F_score', 'M_score']
X = df.drop(columns=[c for c in drop_cols if c in df.columns])

# One-hot encode — same columns as NB3
dummy_cols = [
    'gender', 'region_category', 'membership_category',
    'joined_through_referral', 'preferred_offer_types',
    'medium_of_operation', 'internet_option',
    'used_special_discount', 'offer_application_preference',
    'past_complaint', 'complaint_status', 'RFM_segment',
    'feedback', 'tenure_bucket', 'last_visit_period',
    'txn_value_bucket', 'feedback_sentiment', 'age_bucket',
    'channel_combo'
]

X = pd.get_dummies(
    X,
    columns=[c for c in dummy_cols if c in X.columns],
    drop_first=True,
    dtype=int
)

# Align to exact training columns
X = X.reindex(columns=feature_cols, fill_value=0)
y = df['churn_risk_score'] - 1

print(f"X shape after encoding : {X.shape}")
print(f"Object columns left    : {X.select_dtypes('object').columns.tolist()}")

# ── Train/test split (same seed as NB3) ──────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Test set shape: {X_test.shape}")

# ── STEP 2: SHAP Explainer ───────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Computing SHAP values (1–3 min)...")
print("=" * 60)

explainer = shap.TreeExplainer(xgb)

X_sample = X_test.sample(min(500, len(X_test)), random_state=42)

shap_values = explainer.shap_values(X_sample)

# ── Normalise output shape ────────────────────────────────────
# Older SHAP: list of (samples, features) arrays — one per class
# Newer SHAP: single (samples, features, classes) array
# Normalise to (samples, features, classes) always
if isinstance(shap_values, list):
    shap_values = np.stack(shap_values, axis=2)   # → (samples, features, classes)

print(f"SHAP values shape: {shap_values.shape}")
# Expected: (500, n_features, 5)

# ── STEP 3: Global SHAP Importance ──────────────────────────
print("\nSTEP 3: Global SHAP importance plot")

# Mean absolute SHAP across all samples and all classes
mean_importance = np.abs(shap_values).mean(axis=(0, 2))  # → (features,)

importance_df = pd.DataFrame({
    'feature'       : feature_cols,
    'mean_abs_shap' : mean_importance
}).sort_values('mean_abs_shap', ascending=True).tail(20)

plt.figure(figsize=(10, 8))
plt.barh(
    importance_df['feature'],
    importance_df['mean_abs_shap'],
    color='#3498db'
)
plt.title(
    'Global SHAP — Top 20 Most Important Features\n'
    'Higher = more impact on churn score prediction',
    fontsize=12, fontweight='bold'
)
plt.xlabel('Mean |SHAP Value|')
plt.tight_layout()
plt.savefig('../data/shap_global.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved: data/shap_global.png")

# ── STEP 4: SHAP Summary Plot (Score 5 = highest risk) ──────
print("STEP 4: SHAP summary beeswarm plot (Score 5)")

plt.figure(figsize=(12, 9))
shap.summary_plot(
    shap_values[:, :, 4],   # class index 4 = churn score 5
    X_sample,
    feature_names=feature_cols,
    max_display=20,
    show=False
)
plt.title(
    'SHAP Summary — Features Driving Score 5 (Highest Risk)',
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
plt.savefig('../data/shap_summary.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved: data/shap_summary.png")

# ── STEP 5: Local SHAP — one example per churn score ─────────
print("STEP 5: Local SHAP waterfall plots")

preds = xgb.predict(X_sample)

# Pick one example per predicted class (scores 1-5)
sample_examples = []
for cls in range(5):
    idxs = np.where(preds == cls)[0]
    if len(idxs) > 0:
        sample_examples.append(idxs[0])

n_examples = len(sample_examples)
fig, axes  = plt.subplots(1, n_examples, figsize=(5 * n_examples, 6))
if n_examples == 1:
    axes = [axes]

fig.suptitle(
    'Local SHAP — Why did each customer get their score?',
    fontsize=13, fontweight='bold'
)

for ax, sample_i in zip(axes, sample_examples):
    pred_class = int(xgb.predict(X_sample.iloc[[sample_i]])[0])
    sv         = shap_values[sample_i, :, pred_class]

    shap_df = pd.DataFrame({
        'feature'  : feature_cols,
        'shap'     : sv
    })
    shap_df['abs_shap'] = shap_df['shap'].abs()
    top_feats           = shap_df.nlargest(8, 'abs_shap')

    colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in top_feats['shap']]

    ax.barh(top_feats['feature'], top_feats['shap'], color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title(f'Predicted Score {pred_class + 1}', fontsize=11)
    ax.set_xlabel('SHAP Value')
    ax.tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.savefig('../data/shap_local.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved: data/shap_local.png")

# ── STEP 6: Extract top SHAP reason per customer ─────────────
print("\nSTEP 6: Extracting top SHAP reason per customer")

top_reasons = []

for i in range(len(X_sample)):
    # Average |SHAP| across all 5 classes for this customer → (features,)
    row_shap = np.abs(shap_values[i]).mean(axis=1)

    top_idx  = np.argmax(row_shap)

    pred_score = int(xgb.predict(X_sample.iloc[[i]])[0]) + 1

    top_reasons.append({
        'sample_index'     : X_sample.index[i],
        'top_shap_feature' : feature_cols[top_idx],
        'top_shap_value'   : round(float(row_shap[top_idx]), 4),
        'predicted_score'  : pred_score
    })

shap_reasons_df = pd.DataFrame(top_reasons)
shap_reasons_df.to_csv('../data/shap_values.csv', index=False)
print("Saved: data/shap_values.csv")

print("\nTop 10 most common SHAP drivers:")
print(shap_reasons_df['top_shap_feature'].value_counts().head(10))

print("\n Notebook 4 Complete. Run notebook 06 next.")