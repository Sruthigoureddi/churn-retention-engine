# 🎯 Churn Risk Prediction & AI Retention Engine

An end-to-end machine learning pipeline that predicts customer churn risk on a 1–5 scale and generates AI-powered, personalised retention strategies for at-risk customers — built for the **HackerEarth Churn Risk Rate Challenge**.

## Overview

This project goes beyond a standard churn classifier. It combines a tuned ensemble model with SHAP explainability and a generative AI layer that turns model predictions into concrete, actionable retention plans a customer success team could use the same day.

**Pipeline:** Data Cleaning → Feature Engineering → Model Training → Explainability → AI Retention Engine

## Features

- **Multi-class churn prediction** (Score 1–5: Minimal → Critical risk) using a weighted ensemble of XGBoost, LightGBM, and Random Forest
- **40+ engineered features** including RFM segmentation, engagement scoring, recency decay, and behavioural flags
- **SHAP explainability** to surface the top drivers behind each prediction
- **AI-generated retention strategies** via Groq's Llama 3.1 8B — personalised messaging, channel recommendations, quick wins, and KPIs for each at-risk customer
- **Interactive Streamlit dashboard** for single-customer lookups and batch analysis
- **PDF & JSON export** of retention strategies for sharing with stakeholders

## Tech Stack

| Layer | Tools |
|---|---|
| Data & Modeling | Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM |
| Explainability | SHAP |
| Generative AI | Groq API (Llama 3.1 8B) |
| Dashboard | Streamlit |
| Reporting | ReportLab (PDF generation) |

## Project Structure

```
churn_risk_score/
├── app/
│   ├── 06_app.py              # Streamlit dashboard (UI layer)
│   └── retention_engine.py    # Feature engineering, prediction, AI logic
├── models/
│   ├── xgb_model.pkl
│   ├── lgbm_model.pkl
│   ├── rf_model.pkl
│   └── feature_cols.pkl
├── data/
│   ├── train.csv                  # original raw dataset
│   ├── train_cleaned.csv          # after NB01 cleaning
│   ├── train_features.csv         # after NB02 feature engineering
│   ├── predictions.csv            # model predictions for batch analysis
│   ├── shap_values.csv            # top SHAP driver per customer
│   ├── eda_overview.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── shap_summary.png
│   ├── shap_global.png
│   └── shap_local.png
├── notebooks/
│   ├── 01_data_cleaning_eda.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 05_shap_explainability.py
├── requirements.txt
└── README.md
```

> `label_encoders.pkl` is excluded since the app hardcodes the exact encoder mappings directly — see `retention_engine.py`.

## How It Works

1. **Data Cleaning (NB01)** — handles missing values, invalid entries (`-999`, negative transaction amounts), and drops non-predictive identifier columns.
2. **Feature Engineering (NB02)** — derives tenure from joining date, RFM scores, engagement composite score, dormancy flags, and behavioural combination signals (e.g. high spend + low loyalty).
3. **Model Training (NB03)** — trains XGBoost, LightGBM, and Random Forest, then combines them in a 45/45/10 weighted soft-voting ensemble.
4. **Explainability (NB05)** — computes SHAP values to identify which features drive each prediction.
5. **Retention Engine (App)** — takes a customer's raw profile, silently computes all engineered features, runs the ensemble for a churn score, and prompts an LLM to generate a structured retention strategy: urgency level, root cause diagnosis, three channel-specific strategies, quick wins, pitfalls to avoid, and success metrics to track.

## Visualizations

**Exploratory Data Analysis** — churn score distribution, membership trends, and feature relationships:

![EDA Overview](data/eda_overview.png)

**Feature Correlation** — relationships between numeric features and churn risk:

![Correlation Heatmap](data/correlation_heatmap.png)

**Feature Importance** — which features matter most across the ensemble:

![Feature Importance](data/feature_importance.png)

**Model Comparison** — performance across XGBoost, LightGBM, and Random Forest:

![Model Comparison](data/model_comparison.png)

**SHAP Summary** — feature impact direction and magnitude for Score 5 (highest risk):

![SHAP Summary](data/shap_summary.png)

**SHAP Global Importance** — top 20 features ranked by mean absolute SHAP value:

![SHAP Global Importance](data/shap_global.png)

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/churn-retention-engine.git
cd churn-retention-engine
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your Groq API key

Get a free key (no billing required) at [console.groq.com](https://console.groq.com) → Sign up → API Keys → Create Key.

Create a `.env` file in the `app/` folder:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

### 4. Run the dashboard

```bash
cd app
streamlit run 06_app.py
```

## Usage

**Single Customer Analysis** — enter a customer's raw profile (demographics, engagement, transaction history, complaints, feedback) and click **Predict Churn Risk Score**. Once predicted, click **Generate Retention Strategy** to get an AI-generated, personalised retention plan.

**Batch Analysis** — upload a `predictions.csv` file (produced by the model training notebook) to automatically analyse the highest-risk customers and export results as JSON or PDF.

## Model Performance Notes

The ensemble shows strong recall for Critical risk (Score 5) customers but a known recall gap for High risk (Score 4), where the model sometimes under-predicts severity due to class imbalance in the original dataset. A post-hoc correction rule compares combined Score 4 + Score 5 probability against Score 3 probability to address this systematically.

## Deployment

This app is deployed on [Streamlit Community Cloud](https://streamlit.io/cloud). To deploy your own instance:

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account
3. Create a new app, pointing to `app/06_app.py`
4. Add `GROQ_API_KEY` under **Advanced settings → Secrets**
5. Deploy

## Acknowledgements

Built as part of the HackerEarth Churn Risk Rate Challenge. AI-powered retention recommendations generated via Groq's Llama 3.1 8B Instant model.

## License

This project is open source and available for educational and portfolio purposes.