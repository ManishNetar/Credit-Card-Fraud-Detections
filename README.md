# Credit Card Fraud Detection

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-card-fraud-detections-83okmrmrsbeixksugufsyv.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-Tuning-1976D2)

Detecting credit card fraud is a classic imbalanced classification problem: miss a fraud and you lose money; flag a genuine card and you annoy the customer.

This project walks through the full pipeline—EDA, preprocessing, **5-fold stratified cross-validation**, **Optuna hyperparameter tuning**, and **threshold optimization**—and ships the result as an interactive web app.

👉 **[Try the Live App on Streamlit](https://credit-card-fraud-detections-83okmrmrsbeixksugufsyv.streamlit.app/)**

---

## Workflow at a Glance

`Raw CSV (10k txns)` → `EDA & IQR Clipping` → `ColumnTransformer (Scale + OHE)` → `5-Fold Stratified CV + Optuna` → `ROC Threshold Tuning` → `Streamlit App`

---

## Dataset Snapshot

- **Source:** `credit_card_fraud.csv` — 10,000 transactions, 10 columns
- **Data Quality:** 0 missing values, 0 duplicate rows
- **Class Imbalance:** ~1.51% fraud (`is_fraud = 1`), ~98.49% genuine
- **Features Used (8):** `amount`, `transaction_hour`, `foreign_transaction`, `location_mismatch`, `device_trust_score`, `velocity_last_24h`, `cardholder_age`, `merchant_category` *(dropped `transaction_id`)*

> **Why Accuracy isn't the headline metric:** On a 1.5% fraud dataset, a dumb model that predicts "Not Fraud" every time gets ~98.5% accuracy. Here, decisions are driven by **F1 Score, Precision, Recall, and ROC-AUC**.

---

## 5-Fold CV Results (After Optuna Tuning)

| Model | Avg Best Thresh | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Key Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression | 0.6262 | 0.9606 | 0.3021 | 0.9750 | 0.4528 | 0.9892 | `C=0.0052`, `class_weight='balanced'` |
| **Decision Tree** | **0.3996** | **0.9979** | **0.9101** | **0.9583** | **0.9324** | **0.9790** | `max_depth=9`, `min_samples_split=10`, `min_samples_leaf=2`, `entropy` |
| Random Forest | 0.1649 | 0.9946 | 0.7867 | 1.0000 | 0.8686 | 0.9997 | `n_estimators=300`, `max_depth=15`, `bootstrap=False` |
| Gradient Boosting | 0.2234 | 0.9975 | 0.8772 | 0.9750 | 0.9227 | 0.9863 | `n_estimators=300`, `lr=0.0103`, `max_depth=12` |

### What the numbers actually tell us
- **Best overall balance (F1):** **Decision Tree** leads with `0.9324` F1 (`91.0%` precision, `95.8%` recall).
- **Strongest ranking & zero missed fraud:** **Random Forest** hits `0.9997` ROC-AUC and `1.0000` recall—useful if catching every single fraud matters more than extra false alarms (`78.7%` precision).
- **Close runner-up:** **Gradient Boosting** stays tight behind with `0.9227` F1 and `97.5%` recall.

---

## Engineering Notes & Next Steps

To move this from a strong portfolio notebook to a production-grade fraud engine:
1. **Strict Holdout Validation:** Move IQR clipping strictly inside the training split/pipeline and lock a single out-of-fold threshold rather than tuning per validation fold.
2. **PR-AUC & Cost-Sensitive Thresholding:** Optimize thresholds against actual business cost (false decline friction vs. fraud loss) instead of only Youden's J (`TPR - FPR`).
3. **Model Serialization:** Export the complete fitted `Pipeline` (preprocessor + model) alongside the chosen threshold via `joblib` so training and Streamlit inference stay identical.

---

## Project Structure

```text
├── fraud_detection.ipynb   # EDA, preprocessing, Optuna tuning, feature importance
├── credit_card_fraud.csv   # Transaction dataset
├── app.py                  # Streamlit web application
└── README.md               # Project overview & results
