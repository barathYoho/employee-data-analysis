
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, f1_score


# --------------------------------------------------
# 1. LOAD THE DATASET
# --------------------------------------------------

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\n========== CUSTOMER CHURN ANALYSIS ==========")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. DATA CLEANING
# --------------------------------------------------

# Convert TotalCharges into numeric format

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove customer ID because it is not useful for prediction

df = df.drop(columns=["customerID"])


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

# Feature 1: Group customers based on tenure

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

# Feature 2: Calculate average spending per month

df["spend_per_month"] = (
    df["TotalCharges"] /
    df["tenure"].replace(0, np.nan)
)

# Feature 3: Count the number of services used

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

# Feature 4: Identify month-to-month customers

df["month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

# Feature 5: Identify customers with online security

df["online_security"] = (
    df["OnlineSecurity"] == "Yes"
).astype(int)


print("\nFive new features created successfully!")

print("\nNew feature examples:")

print(df[[
    "tenure_group",
    "spend_per_month",
    "service_count",
    "month_to_month",
    "online_security"
]].head())


# --------------------------------------------------
# 4. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop(columns=["Churn"])

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# --------------------------------------------------
# 5. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTest data is reserved for final evaluation.")


# --------------------------------------------------
# 6. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# --------------------------------------------------

numeric_columns = [
    col for col in X_train.columns
    if pd.api.types.is_numeric_dtype(X_train[col])
]

categorical_columns = [
    col for col in X_train.columns
    if col not in numeric_columns
]

print("\nNumber of numerical columns:", len(numeric_columns))
print("Number of categorical columns:", len(categorical_columns))


# --------------------------------------------------
# 7. NUMERICAL PREPROCESSING
# --------------------------------------------------

numeric_process = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# --------------------------------------------------
# 8. CATEGORICAL PREPROCESSING
# --------------------------------------------------

categorical_process = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# --------------------------------------------------
# 9. COLUMN TRANSFORMER
# --------------------------------------------------

preprocessor = ColumnTransformer(transformers=[
    ("numbers", numeric_process, numeric_columns),
    ("categories", categorical_process, categorical_columns)
])

print("\nColumnTransformer created successfully!")


# --------------------------------------------------
# 10. LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

logistic_model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])


# --------------------------------------------------
# 11. RANDOM FOREST PIPELINE
# --------------------------------------------------

forest_model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


# --------------------------------------------------
# 12. DUMMY CLASSIFIER PIPELINE
# --------------------------------------------------

dummy_model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", DummyClassifier(
        strategy="most_frequent"
    ))
])


print("\nAll three model pipelines created successfully!")


# --------------------------------------------------
# 13. FIVE-FOLD CROSS-VALIDATION
# --------------------------------------------------

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

f1_metric = make_scorer(
    f1_score,
    zero_division=0
)

scoring_methods = {
    "roc_auc": "roc_auc",
    "f1": f1_metric
}


# --------------------------------------------------
# 14. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model,
    "Dummy Classifier": dummy_model
}

results = []

print("\n========== MODEL EVALUATION ==========")

for name, model in models.items():

    print("\nTraining:", name)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cross_validation,
        scoring=scoring_methods,
        n_jobs=1
    )

    roc_auc = scores["test_roc_auc"].mean()
    f1 = scores["test_f1"].mean()

    roc_auc_std = scores["test_roc_auc"].std()
    f1_std = scores["test_f1"].std()

    results.append({
        "Model": name,
        "CV ROC-AUC": round(roc_auc, 4),
        "CV F1": round(f1, 4),
        "ROC-AUC Std": round(roc_auc_std, 4),
        "F1 Std": round(f1_std, 4)
    })

    print("Average ROC-AUC:", round(roc_auc, 4))
    print("Average F1:", round(f1, 4))


# --------------------------------------------------
# 15. DISPLAY RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n========== BASELINE MODEL RESULTS ==========")

print(
    results_df[
        ["Model", "CV ROC-AUC", "CV F1"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 16. SAVE RESULTS TABLE
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/baseline_model_results.csv",
    index=False
)

print("\nResults table saved successfully!")

print("File: reports/baseline_model_results.csv")


# --------------------------------------------------
# 17. FIND THE BEST BASELINE MODEL
# --------------------------------------------------

best_model = results_df.loc[
    results_df["CV ROC-AUC"].idxmax()
]

print("\n========== BEST BASELINE MODEL ==========")

print("Best model:", best_model["Model"])
print("ROC-AUC:", best_model["CV ROC-AUC"])
print("F1 Score:", best_model["CV F1"])


# --------------------------------------------------
# 18. TASK SUMMARY
# --------------------------------------------------

print("\n========== TASK 2 SUMMARY ==========")

print("1. Five new features were created.")
print("2. ColumnTransformer was used for preprocessing.")
print("3. Logistic Regression baseline was evaluated.")
print("4. Random Forest baseline was evaluated.")
print("5. Dummy Classifier was added as a bonus.")
print("6. Five-fold cross-validation was completed.")
print("7. ROC-AUC and F1 scores were recorded.")
print("8. The held-out test set was not used for model selection.")

print("\nTASK 2 COMPLETED SUCCESSFULLY!")
