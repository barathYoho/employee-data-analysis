import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    precision_score
)

print("\n========== TASK 18: FINAL CHURN MODEL ==========")

# 1. LOAD DATASET

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\nDataset loaded:", df.shape)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.drop(columns=["customerID"])


# 2. FEATURE ENGINEERING

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 months",
        "13-24 months",
        "25-48 months",
        "49-72 months"
    ]
)

df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

services = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

df["service_count"] = (
    df[services] == "Yes"
).sum(axis=1)

df["month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

df["online_security"] = (
    df["OnlineSecurity"] == "Yes"
).astype(int)


# 3. SEPARATE FEATURES AND TARGET

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 4. PREPROCESSING

numeric_columns = [
    col for col in X_train.columns
    if pd.api.types.is_numeric_dtype(X_train[col])
]

categorical_columns = [
    col for col in X_train.columns
    if col not in numeric_columns
]

numeric_process = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_process = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numbers", numeric_process, numeric_columns),
    ("categories", categorical_process, categorical_columns)
])


# 5. CREATE FINAL XGBOOST PIPELINE

positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

scale_weight = negative_count / positive_count

final_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nXGBoost class weight:", round(scale_weight, 2))


# 6. SELECT BUSINESS THRESHOLD USING TRAINING DATA

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nFinding threshold using training validation predictions...")

oof_probabilities = cross_val_predict(
    final_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=1
)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_train, oof_probabilities)
)

valid_thresholds = np.where(
    recall_values[:-1] >= 0.75
)[0]

if len(valid_thresholds) > 0:
    selected_index = valid_thresholds[-1]
    selected_threshold = thresholds[selected_index]
else:
    selected_threshold = 0.5

print("Selected business threshold:", round(selected_threshold, 4))


# 7. TRAIN FINAL MODEL

print("\nTraining final XGBoost model...")

final_pipeline.fit(X_train, y_train)

print("Model training completed!")


# 8. FINAL TEST EVALUATION

print("\n========== FINAL TEST EVALUATION ==========")

test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

test_auc = roc_auc_score(
    y_test,
    test_probabilities
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

print("ROC-AUC:", round(test_auc, 4))
print("F1 Score:", round(test_f1, 4))
print("Recall:", round(test_recall, 4))
print("Precision:", round(test_precision, 4))

print("\nConfusion Matrix:")
print(matrix)

print("\nConfusion Matrix Explanation:")
print("True Negative:", matrix[0, 0])
print("False Positive:", matrix[0, 1])
print("False Negative:", matrix[1, 0])
print("True Positive:", matrix[1, 1])


# 9. SAVE FINAL RESULTS

os.makedirs("reports", exist_ok=True)

metrics_df = pd.DataFrame([{
    "Model": "XGBoost",
    "Threshold": round(selected_threshold, 4),
    "ROC-AUC": round(test_auc, 4),
    "F1 Score": round(test_f1, 4),
    "Recall": round(test_recall, 4),
    "Precision": round(test_precision, 4)
}])

metrics_df.to_csv(
    "reports/final_evaluation.csv",
    index=False
)

matrix_df = pd.DataFrame(
    matrix,
    index=["Actual_No", "Actual_Yes"],
    columns=["Predicted_No", "Predicted_Yes"]
)

matrix_df.to_csv(
    "reports/confusion_matrix.csv"
)

print("\nEvaluation results saved successfully!")


# 10. SAVE MODEL AND THRESHOLD

model_bundle = {
    "model": final_pipeline,
    "threshold": selected_threshold,
    "feature_columns": list(X_train.columns)
}

joblib.dump(
    model_bundle,
    "churn_model.joblib"
)

print("\nSaved model: churn_model.joblib")


# 11. FINAL SUMMARY

print("\n========== TASK 18 SUMMARY ==========")
print("1. Final XGBoost pipeline trained.")
print("2. Business threshold selected using training data.")
print("3. ROC-AUC and F1 evaluated on the test set.")
print("4. Confusion matrix generated and saved.")
print("5. Model saved using joblib.")

print("\nTASK 18 COMPLETED SUCCESSFULLY!")


