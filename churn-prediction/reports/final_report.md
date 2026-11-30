# Customer Churn Prediction – Final Report

## 1. Problem
The project aims to identify telecom customers who are likely to discontinue their service. Early identification can help the business plan targeted retention activities and reduce avoidable customer loss.

## 2. Data
The project uses the IBM Telco Customer Churn dataset, containing 7,043 customer records and 21 original columns. `customerID` was treated as an identifier and removed. The target variable is `Churn` (`Yes`/`No`). `TotalCharges` was converted to numeric, with blank values treated as missing. Five features were engineered: `tenure_group`, `spend_per_month`, `service_count`, `month_to_month`, and `online_security`. The resulting feature set contains 24 columns. The data was split into 80% training and 20% testing, using stratification and `random_state=42`.

## 3. Method
An XGBoost classifier was used as the selected model. Numerical features were median-imputed and scaled; categorical features were imputed using the most frequent value and one-hot encoded. Class imbalance was addressed using `scale_pos_weight`. The business decision threshold was selected from five-fold out-of-fold training predictions to target at least 75% recall. The fitted preprocessing-and-model pipeline and threshold were saved together using `joblib`. A separate prediction script loads this bundle and produces churn probabilities and labels for a customer CSV.

## 4. Results
At the selected threshold of **0.5386**, the held-out test results were:

- **ROC-AUC:** 0.8446
- **F1 score:** 0.6297
- **Recall:** 0.7594
- **Precision:** 0.5379

Confusion matrix (actual rows: No, Yes; predicted columns: No, Yes):

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 791 | 244 |
| Actual Yes | 90 | 284 |

The model correctly identified 284 customers who churned and missed 90. It also flagged 244 customers who did not churn. The sample prediction workflow was tested on three rows from the source dataset; it predicted two as churn and one as non-churn. These rows were used to test the script, not as new independent customers.

## 5. Limitations
The dataset represents a particular telecom customer population and may not reflect other businesses or current customer behaviour. The class distribution is imbalanced, and the selected threshold trades precision for higher recall, creating false-positive retention contacts. The same stratified test split was already used during Task 17 model comparison and feature-importance analysis, so this final evaluation is reproducible but is not a completely untouched independent assessment. The three prediction examples came from the original dataset and do not demonstrate performance on genuinely new customers.

## 6. Recommendations
Use the model as a decision-support tool, not as an automatic cancellation decision. Review high-probability customers and prioritize suitable retention offers based on contract type, tenure, service usage, and customer value. Track campaign outcomes and false-positive rates. Before production use, validate the model on a later, genuinely unseen customer cohort and review the threshold against the actual cost of retention offers and missed churners.
