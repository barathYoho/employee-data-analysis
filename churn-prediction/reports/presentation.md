# Customer Churn Prediction – 5-Minute Presentation

## Slide 1 – Title and objective (30 seconds)
**Customer Churn Prediction using Machine Learning**

- Objective: identify customers who may discontinue telecom services.
- Business goal: support earlier, more targeted customer-retention actions.

## Slide 2 – Dataset and preparation (45 seconds)
- IBM Telco Customer Churn dataset: 7,043 records and 21 original columns.
- Target: `Churn` (Yes/No); `customerID` removed as an identifier.
- `TotalCharges` converted to numeric; missing values handled in preprocessing.
- 80/20 stratified train-test split with `random_state=42`.

## Slide 3 – Feature engineering and model (60 seconds)
Five engineered features:
- `tenure_group`
- `spend_per_month`
- `service_count`
- `month_to_month`
- `online_security`

Selected model: XGBoost.
- Numeric preprocessing: median imputation and scaling.
- Categorical preprocessing: most-frequent imputation and one-hot encoding.
- Class imbalance handled with `scale_pos_weight`.

## Slide 4 – Final evaluation (75 seconds)
Decision threshold: **0.5386**, selected from out-of-fold training predictions to target at least 75% recall.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8446 |
| F1 score | 0.6297 |
| Recall | 0.7594 |
| Precision | 0.5379 |

Confusion matrix:
- True negatives: 791
- False positives: 244
- False negatives: 90
- True positives: 284

Explain: the model identified 284 actual churners and missed 90. Some non-churning customers were also flagged, so retention teams should review predictions before acting.

## Slide 5 – Saved model and prediction workflow (45 seconds)
- Saved the complete preprocessing and XGBoost pipeline with `joblib` as `churn_model.joblib`.
- `predict_new.py` accepts a customer CSV.
- It generates churn probabilities and predicted labels in `predictions.csv`.
- The sample run processed three rows and predicted two likely churners.
- The three rows were taken from the original dataset to test the workflow, not from a new customer cohort.

## Slide 6 – Limitations and recommendations (45 seconds)
Limitations:
- Dataset may not represent every telecom business or current customer population.
- Higher recall leads to false positives.
- The test split was already used in Task 17 comparisons and feature-importance analysis; it is not a fully untouched final holdout.

Recommendations:
- Use predictions to prioritize human-reviewed retention outreach.
- Evaluate retention campaign outcomes and costs.
- Validate on a later, genuinely unseen customer cohort before production deployment.

## Closing (20 seconds)
The project delivers a trained churn model, final evaluation, a reusable prediction script, and a customer-level probability output. The next step is validation on fresh customer data and measuring whether targeted retention actions reduce churn.
