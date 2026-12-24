# Credit Card Fraud Detection (Optuna + 5-Fold CV)

Catching fraud on an imbalanced dataset is mostly a trade-off between missing real attacks and freezing genuine cards. In this notebook, I ran EDA, IQR clipping on `amount` and `velocity_last_24h`, a `ColumnTransformer` preprocessing pipeline, and 5-fold stratified cross-validation tuned with Optuna across four classifiers.

**Live App:** [Credit Card Fraud Detection on Streamlit](https://credit-card-fraud-detections-83okmrmrsbeixksugufsyv.streamlit.app/)

## Dataset Snapshot

- File: `credit_card_fraud.csv` (10,000 rows, 10 columns, 0 missing values, 0 duplicates)
- Fraud rate: ~1.51% (`is_fraud == 1`)
- Features used: `amount`, `transaction_hour`, `foreign_transaction`, `location_mismatch`, `device_trust_score`, `velocity_last_24h`, `cardholder_age`, `merchant_category` (`transaction_id` dropped)[cite: 6]

## 5-Fold CV Results (After Optuna)

| Model | Best ROC Thresh | Accuracy | Precision | Recall | F1 | ROC-AUC | Key Tuned Params |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.6262 | 0.9606 | 0.3021 | 0.9750 | 0.4528 | 0.9892 | `C=0.0052`, `class_weight='balanced'` |
| **DecisionTree** | **0.3996** | **0.9979** | **0.9101** | **0.9583** | **0.9324** | **0.9790** | `max_depth=9`, `min_samples_split=10`, `min_samples_leaf=2`, `entropy` |
| RandomForest | 0.1649 | 0.9946 | 0.7867 | 1.0000 | 0.8686 | 0.9997 | `n_estimators=300`, `max_depth=15`, `bootstrap=False` |
| GradientBoosting | 0.2234 | 0.9975 | 0.8772 | 0.9750 | 0.9227 | 0.9863 | `n_estimators=300`, `lr=0.0103`, `max_depth=12`[cite: 7] |

## Which Model Actually Wins?

- **For F1 in this run:** **DecisionTree** finishes first (`0.9324` F1, `0.9101` precision, `0.9583` recall), so the notebook verdict matches the table[cite: 7].
- **For ranking & zero missed fraud:** **RandomForest** is hard to ignore (`0.9997` ROC-AUC, `1.0000` recall), though its precision (`0.7867`) means more false alarms[cite: 7].
- **Caveat before shipping:** Thresholds were picked per fold using ROC (`tpr - fpr`), which can flatter F1. Re-check everything on an untouched holdout test set with PR-AUC and cost-based thresholds.

## Project Structure

- `fraud_detection.ipynb` — EDA, plots, preprocessing, Optuna tuning, and feature importance
- `credit_card_fraud.csv` — transaction dataset
- `README.md` — experiment summary and results

## Quick Start

```bash
pip install pandas numpy scikit-learn optuna matplotlib seaborn plotly joblib
