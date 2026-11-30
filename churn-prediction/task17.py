import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    cross_val_score
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    roc_curve,
    recall_score,
    precision_score,
    precision_recall_curve
)
from xgboost import XGBClassifier


# 1. LOAD DATASET

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\n========== CUSTOMER CHURN MODEL TUNING ==========")
print("Dataset loaded:", df.shape)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.drop(columns=["customerID"])


# 2. FEATURE ENGINEERING

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 months", "13-24 months",
            "25-48 months", "49-72 months"]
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

df["service_count"] = (df[services] == "Yes").sum(axis=1)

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

print("\nTraining shape:", X_train.shape)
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


# 5. CREATE THREE MODEL PIPELINES

logistic_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

forest_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

positive_count = (y_train == 1).sum()
negative_count = (y_train == 0).sum()

scale_weight = negative_count / positive_count

xgb_pipeline = Pipeline(steps=[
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

print("\nClass imbalance handled.")
print("XGBoost scale_pos_weight:", round(scale_weight, 2))


# 6. RANDOMIZED SEARCH FOR LOGISTIC REGRESSION

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": ["balanced", None]
}

print("\n========== TUNING LOGISTIC REGRESSION ==========")

logistic_search = RandomizedSearchCV(
    estimator=logistic_pipeline,
    param_distributions=logistic_parameters,
    n_iter=10,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

best_logistic = logistic_search.best_estimator_

print("Best Logistic Parameters:")
print(logistic_search.best_params_)
print("Best Logistic ROC-AUC:", round(
    logistic_search.best_score_, 4
))


# 7. RANDOMIZED SEARCH FOR RANDOM FOREST

forest_parameters = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [None, 5, 10, 15, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"],
    "model__class_weight": ["balanced", "balanced_subsample"]
}

print("\n========== TUNING RANDOM FOREST ==========")

forest_search = RandomizedSearchCV(
    estimator=forest_pipeline,
    param_distributions=forest_parameters,
    n_iter=10,
    scoring="roc_auc",
    cv=cv,
    random_state=42,
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

best_forest = forest_search.best_estimator_

print("Best Random Forest Parameters:")
print(forest_search.best_params_)
print("Best Random Forest ROC-AUC:", round(
    forest_search.best_score_, 4
))


# 8. EVALUATE ALL THREE MODELS

models = {
    "Logistic Regression": best_logistic,
    "Random Forest": best_forest,
    "XGBoost": xgb_pipeline
}

results = []
test_probabilities = {}
print("\n========== MODEL COMPARISON ==========")
for name, model in models.items():

    if name == "Logistic Regression":
        cv_auc = logistic_search.best_score_

    elif name == "Random Forest":
        cv_auc = forest_search.best_score_

    else:
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )
        cv_auc = scores.mean()

    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    test_probabilities[name] = probabilities
    test_auc = roc_auc_score(y_test, probabilities)
    f1 = f1_score(y_test, predictions, zero_division=0)
    results.append({
        "Model": name,
        "CV ROC-AUC": round(cv_auc, 4),
        "Test ROC-AUC": round(test_auc, 4),
        "Test F1": round(f1, 4)
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nComparison table saved!")


# 9. ROC CURVE COMPARISON

plt.figure(figsize=(9, 6))

for name, probabilities in test_probabilities.items():

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_value = roc_auc_score(y_test, probabilities)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_value:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Model")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/model_comparison_roc.png",
    dpi=300
)

plt.show()

print("ROC chart saved!")


# 10. SELECT BEST MODEL

best_model_name = results_df.loc[
    results_df["CV ROC-AUC"].idxmax(),
    "Model"
]

best_model = models[best_model_name]

print("\nBest model based on CV ROC-AUC:", best_model_name)


# 11. CHOOSE THRESHOLD FOR 75% RECALL
oof_probabilities = np.zeros(len(X_train))

for train_index, valid_index in cv.split(X_train, y_train):

    fold_model = best_model.__class__(
        best_model.steps
    )

    fold_model.fit(
        X_train.iloc[train_index],
        y_train.iloc[train_index]
    )

    oof_probabilities[valid_index] = (
        fold_model.predict_proba(
            X_train.iloc[valid_index]
        )[:, 1]
    )

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_train, oof_probabilities)
)

valid_thresholds = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid_thresholds) > 0:

    selected_index = valid_thresholds[-1]
    selected_threshold = thresholds[selected_index]

else:

    selected_threshold = 0.5

print("\n========== BUSINESS THRESHOLD ==========")
print("Selected threshold:", round(selected_threshold, 4))
best_probabilities = test_probabilities[best_model_name]
threshold_predictions = (
    best_probabilities >= selected_threshold
).astype(int)
business_recall = recall_score(
    y_test,
    threshold_predictions
)
business_precision = precision_score(
    y_test,
    threshold_predictions,
    zero_division=0
)

business_f1 = f1_score(
    y_test,
    threshold_predictions,
    zero_division=0
)

print("Test Recall:", round(business_recall, 4))
print("Test Precision:", round(business_precision, 4))
print("Test F1:", round(business_f1, 4))

print("\nBusiness explanation:")
print(
    "The threshold is selected to identify at least "
    "75% of churners on training validation predictions."
)
print(
    "Higher recall helps the business identify more "
    "customers who may leave."
)

# 12. FEATURE IMPORTANCE
from sklearn.inspection import permutation_importance

importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance_result.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

top_features = importance_df.head(5)

print("\n========== TOP 5 IMPORTANT FEATURES ==========")
print(top_features.to_string(index=False))

plt.figure(figsize=(9, 6))

plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.xlabel("Permutation Importance (ROC-AUC decrease)")
plt.ylabel("Feature")
plt.title(f"Top 5 Feature Importances - {best_model_name}")
plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.show()

print("Feature importance chart saved!")


# 13. BUSINESS INTERPRETATION

business_meanings = {
    "tenure": "Longer-serving customers may have stronger loyalty.",
    "tenure_group": "Newer customers may need more attention.",
    "Contract": "Month-to-month customers may be more likely to leave.",
    "month_to_month": "Customers without long-term contracts may need retention offers.",
    "MonthlyCharges": "Higher monthly bills may increase cancellation risk.",
    "TotalCharges": "Customer spending can indicate the value of the relationship.",
    "spend_per_month": "Average monthly spending helps understand customer spending patterns.",
    "service_count": "Customers using more services may be more connected to the company.",
    "online_security": "Online security subscriptions may indicate stronger service engagement.",
    "InternetService": "Internet service type may influence customer satisfaction.",
    "PaymentMethod": "Payment preferences may be associated with churn behaviour.",
    "TechSupport": "Technical support availability may affect customer retention.",
    "OnlineSecurity": "Security service usage may influence customer loyalty."
}

print("\n========== TOP 5 FEATURES: BUSINESS MEANING ==========")

for feature in top_features["Feature"]:

    meaning = business_meanings.get(
        feature,
        "This feature may help explain differences in customer churn."
    )

    print(f"{feature}: {meaning}")


# 14. FINAL SUMMARY

print("\n========== TASK 17 SUMMARY ==========")

print("1. XGBoost was added with imbalance handling.")
print("2. Logistic Regression was tuned.")
print("3. Random Forest was tuned.")
print("4. All three models were compared.")
print("5. ROC curves were plotted together.")
print("6. A threshold targeting 75% recall was selected.")
print("7. Feature importance was visualised.")
print("8. Top five features were explained in business terms.")

print("\nTASK 17 COMPLETED SUCCESSFULLY!")
