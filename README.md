# Customer Churn Prediction & Retention Intelligence System

An end-to-end, production-oriented Data Science & Machine Learning web application that predicts telecom customer churn, explains predictions using **SHAP**, quantifies revenue exposure, and generates actionable retention recommendations—backed by a **7-page Streamlit dashboard**, **Scikit-learn Pipelines**, **SQLite + SQLAlchemy persistence**, and **pytest** verification.

---

## Business Problem

Acquiring a new telecom customer costs significantly more than retaining an existing one. In the **IBM Telco Customer Churn** dataset (7,043 customers), **1,869 customers (26.54%) churned**, representing **$139,130.85/month (~$1.67M annualized)** in lost recurring revenue.

Businesses need more than a static accuracy metric—they need:
1. Accurate churn probability scoring tuned to catch at-risk customers (**recall**) without wasting budget on unnecessary discounts (**precision**).
2. Transparent, non-technical explanations (**SHAP**) answering *why* each customer is flagged.
3. Prioritized, customer-specific **retention recommendations** and segment-level revenue-at-risk analytics.
4. Both **individual** real-time scoring and **batch CSV** prediction with audit logging.

---

## System Architecture

```mermaid
flowchart LR
    A["IBM Telco CSV<br/>(7,043 rows, 21 cols)"] --> B["Data Loader & Validator<br/>src/data_loader.py"]
    B --> C["Cleaning & Stratified Split<br/>80% Train / 20% Test"]
    C --> D["Leakage-Free Pipeline<br/>TelcoFeatureEngineer + ColumnTransformer"]
    D --> E["5-Fold Stratified CV & Tuning<br/>LR, DT, RF, GB, XGBoost"]
    E --> F["Evaluation & Diagnostics<br/>ROC-AUC, PR-AUC, CIs, Thresholds"]
    E --> G["SHAP Explainability<br/>TreeExplainer (Global & Local)"]
    E --> H["Model Artifacts<br/>Joblib + JSON Registry"]
    H --> I["Inference & Retention Engine<br/>src/prediction.py & retention.py"]
    I --> J["SQLite + SQLAlchemy<br/>Customers, Predictions, Metrics"]
    I --> K["7-Page Streamlit Dashboard<br/>Dark Navy & Blue UI"]
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Data Science** | Python 3.14, Pandas, NumPy, SciPy |
| **Machine Learning** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `RandomizedSearchCV`), XGBoost, Joblib |
| **Explainable AI** | SHAP (`TreeExplainer` / `LinearExplainer` / `KernelExplainer`) |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Dashboard UI** | Streamlit, Custom CSS, Responsive HTML KPI/Recommendation Cards |
| **Database** | SQLite, SQLAlchemy ORM |
| **Testing & Quality** | Pytest |

---

## Project Structure

```text
customer-churn-intelligence/
├── app.py                        # Main Streamlit entrypoint (7-page router)
├── config.py                     # Paths, schema, theme palette, thresholds
├── requirements.txt              # Project dependencies
├── .gitignore
├── data/
│   ├── raw/                      # WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── processed/                # telco_churn_cleaned.csv
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_model_training.ipynb
├── src/
│   ├── data_loader.py            # CSV loading, schema validation, quality report
│   ├── feature_engineering.py    # Leakage-free TelcoFeatureEngineer transformer
│   ├── preprocessing.py          # Cleaning, IQR outliers, Pipeline, splits
│   ├── model_training.py         # 5-fold CV tuning, comparison, persistence
│   ├── evaluation.py             # Metrics, curves, bootstrap CIs, slice analysis
│   ├── explainability.py         # Global & local SHAP + business-friendly labels
│   ├── prediction.py             # Single & batch inference + risk tiering
│   └── retention.py              # Prioritized recommendation engine
├── database/
│   ├── models.py                 # SQLAlchemy ORM tables
│   └── db.py                     # Engine, session, CRUD & audit logging
├── dashboard/
│   ├── ui_utils.py               # Dark-navy CSS, KPI cards, Plotly theme
│   ├── overview.py               # Page 1: Executive Dashboard
│   ├── eda.py                    # Page 2: Exploratory Data Analysis
│   ├── model_performance.py      # Page 3: ML Model Performance
│   ├── prediction.py             # Page 4: Individual Customer Prediction
│   ├── retention.py              # Page 5: Retention Intelligence Center
│   ├── batch_prediction.py       # Page 6: Batch CSV Prediction
│   └── explainability.py         # Page 7: Explainable AI (SHAP)
├── models/                       # Persisted Joblib pipelines & model_metadata.json
├── reports/                      # model_evaluation_results.json & SHAP summary JSON
└── tests/
    ├── test_data_validation.py
    ├── test_preprocessing.py
    └── test_prediction.py
```

---

## Dataset Information

- **Source:** [IBM Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records:** 7,043 customers × 21 columns (19 input features, `customerID`, binary `Churn` target)
- **Target Balance:** 5,174 Retained (73.46%) | 1,869 Churned (26.54%) — imbalance ratio **1 : 2.77**
- **Data Quality Finding:** 11 blank string values (`" "`) in `TotalCharges` for newly onboarded customers; handled cleanly by coercing to `NaN`, recording `total_charges_missing_flag`, and imputing strictly inside the Scikit-learn `Pipeline`.

---

## Actual Model Evaluation Results

Models were trained on an **80/20 stratified split** (`5,634` train / `1,409` untouched test) using **5-fold Stratified Cross-Validation** and `RandomizedSearchCV`. All imputation, scaling, quantile cutoffs, and one-hot encoding fit strictly inside training folds (zero data leakage).

**Selection Criterion:** Composite CV score `0.45 × ROC-AUC + 0.35 × PR-AUC + 0.20 × F1` (never accuracy alone).

| Model | CV ROC-AUC | CV PR-AUC | CV F1 | Test ROC-AUC | Test PR-AUC | Test Recall | Test Precision | Test F1 | Test Accuracy | Brier | Opt. F1 Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Baseline (Majority) | 0.5000 | 0.2654 | 0.0000 | 0.5000 | — | 0.0000 | 0.0000 | 0.0000 | 0.7346 | — | — |
| Logistic Regression | 0.8451 | 0.6617 | 0.5931 | 0.8426 | 0.6380 | 0.5187 | 0.6510 | 0.5774 | 0.7984 | 0.1375 | 0.32 |
| Decision Tree | 0.8270 | 0.6097 | 0.6177 | 0.8308 | 0.6248 | 0.7513 | 0.5128 | 0.6095 | 0.7445 | 0.1718 | 0.59 |
| **★ Random Forest (Selected)** | **0.8471** | **0.6608** | **0.6334** | **0.8437** | **0.6561** | **0.7781** | **0.5419** | **0.6389** | **0.7665** | **0.1563** | **0.50** |
| Gradient Boosting | 0.8488 | 0.6640 | 0.5799 | 0.8453 | 0.6625 | 0.4973 | 0.6691 | 0.5706 | 0.8013 | 0.1356 | 0.28 |
| XGBoost | 0.8489 | 0.6684 | 0.5875 | 0.8470 | 0.6645 | 0.5027 | 0.6667 | 0.5732 | 0.8013 | 0.1349 | 0.32 |

### Key Modeling Takeaway
- **XGBoost** achieved the highest pure ranking scores (`0.8470` Test ROC-AUC, `0.6684` CV PR-AUC), while **Random Forest** (`class_weight="balanced_subsample"`, `n_estimators=300`, `min_samples_leaf=10`) achieved the highest **composite CV score (`0.7392`)** and caught **291 of 374 churners (`77.81%` recall)** on the hold-out test set (`TN=789, FP=246, FN=83, TP=291`).
- In the dashboard's **Threshold Trade-Off** view and sidebar settings, stakeholders can tune decision thresholds dynamically based on retention campaign budgets and customer lifetime value.

---

## Key Business Insights (Verified from Data & SHAP)

- **Contract Lock-In Gap:** Month-to-month customers churn at **42.7%**, compared to **2.8%** for two-year contracts (**15.3× higher risk**).
- **Early Lifecycle Vulnerability:** Customers in their first 12 months churn at **47.4%**.
- **Fiber Optic & Support Exposure:** Fiber optic subscribers churn at **41.9%**, and customers lacking Tech Support churn at **41.6%**.
- **Payment Friction:** Electronic check users churn at **45.3%**, far above automatic payment methods.
- **Top Global SHAP Drivers (`TreeExplainer`, 350 hold-out samples):** Contract Category (`0.0531`), Internet Service (`0.0435`), Contract Type (`0.0406`), Online Security (`0.0284`), Contract Length (`0.0282`), Month-to-Month indicator (`0.0277`), Tenure Group (`0.0270`), and Customer Tenure (`0.0268`).

---

## Installation & Execution

### 1. Create & Activate Virtual Environment

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify Dataset

Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside `data/raw/`. (Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) if not already present.)

### 4. Train Models & Generate Evaluation / SHAP Artifacts

```bash
python -m src.model_training
```

### 5. Run Automated Tests

```bash
pytest -v
```

Latest verified test suite result: **19 passed**.

### 6. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

---

## Dashboard Modules

1. **Executive Dashboard** — KPI cards, churn donut, contract/internet/tenure charts, computed insights, SQLite readiness.
2. **Exploratory Data Analysis** — Interactive segment filters, demographic/contract/service/payment views, box plots, scatter plots, Pearson correlation heatmap, IQR outliers, and raw data quality audit.
3. **ML Model Performance** — Baseline vs 5-model table, ROC/PR/calibration curves, confusion matrices, classification reports, threshold trade-off curve, slice-based error analysis, and hyperparameter metadata.
4. **Customer Churn Prediction** — 19-feature interactive form with quick sample profiles, probability gauge, risk badge, local SHAP diverging bar chart, tailored recommendations, and SQLite audit history.
5. **Retention Intelligence** — Full-base scoring, expected monthly revenue at risk, Contract × Internet segment table, priority outreach queue, and downloadable CSV report.
6. **Batch Prediction** — CSV upload with downloadable template, schema validation, bulk scoring, risk distribution visuals, SQLite logging, and CSV export.
7. **Explainable AI (SHAP)** — Grouped global importance, top 15 encoded features, interactive Plotly SHAP beeswarm plot, and per-customer explanation explorer.

---

## Limitations & Future Improvements

- **Static Snapshot:** The IBM Telco dataset lacks longitudinal usage logs, support ticket sentiment, or competitor pricing; real-world deployments benefit from time-windowed behavioral features.
- **Causal Inference:** SHAP reflects model correlations, not guaranteed causal effects. Retention offers should be A/B tested via uplift modeling before broad rollout.
- **Future Enhancements:**
  - Uplift modeling & ROI-weighted threshold optimization per customer CLV.
  - Automated drift monitoring (PSI / KS tests) and scheduled retraining pipeline.
  - FastAPI REST scoring endpoint and Docker containerization for cloud deployment.
  - 
# Customer Churn Prediction & Retention Intelligence

[🚀 View Live Project](https://customer-churn-prediction-retention-intelligence-g7etsarsnbptb.streamlit.app/)

