import argparse
import joblib
import numpy as np
import pandas as pd

print("\n========== NEW CUSTOMER CHURN PREDICTION ==========")

parser = argparse.ArgumentParser(
    description="Predict customer churn from a CSV file."
)

parser.add_argument(
    "input_csv",
    nargs="?",
    default="data/new_customers.csv",
    help="Path to the new customer CSV file"
)

parser.add_argument(
    "--output",
    default="predictions.csv",
    help="Path for the prediction output CSV"
)

args = parser.parse_args()


# 1. LOAD SAVED MODEL

model_bundle = joblib.load("churn_model.joblib")

model = model_bundle["model"]
threshold = model_bundle["threshold"]
feature_columns = model_bundle["feature_columns"]

print("Saved model loaded successfully!")
print("Decision threshold:", round(threshold, 4))


# 2. LOAD NEW CUSTOMER DATA

new_customers = pd.read_csv(args.input_csv)

print("\nNew customer data loaded:", new_customers.shape)

customer_ids = (
    new_customers["customerID"].copy()
    if "customerID" in new_customers.columns
    else pd.Series(
        range(1, len(new_customers) + 1),
        name="Customer_Number"
    )
)

new_customers = new_customers.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
)


# 3. CHECK REQUIRED COLUMNS

engineered_features = [
    "tenure_group",
    "spend_per_month",
    "service_count",
    "month_to_month",
    "online_security"
]

required_columns = [
    col for col in feature_columns
    if col not in engineered_features
]

missing_columns = [
    col for col in required_columns
    if col not in new_customers.columns
]

if missing_columns:
    raise ValueError(
        "Missing required customer columns: "
        + ", ".join(missing_columns)
    )


# 4. FEATURE ENGINEERING

new_customers["TotalCharges"] = pd.to_numeric(
    new_customers["TotalCharges"],
    errors="coerce"
)

new_customers["tenure_group"] = pd.cut(
    new_customers["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        "0-12 months",
        "13-24 months",
        "25-48 months",
        "49-72 months"
    ]
)

new_customers["spend_per_month"] = (
    new_customers["TotalCharges"] /
    new_customers["tenure"].replace(0, np.nan)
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

new_customers["service_count"] = (
    new_customers[services] == "Yes"
).sum(axis=1)

new_customers["month_to_month"] = (
    new_customers["Contract"] == "Month-to-month"
).astype(int)

new_customers["online_security"] = (
    new_customers["OnlineSecurity"] == "Yes"
).astype(int)


# 5. PREPARE DATA FOR PREDICTION

new_customers = new_customers[feature_columns]

print("Customer features prepared successfully!")


# 6. PREDICT CHURN

probabilities = model.predict_proba(
    new_customers
)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

churn_labels = np.where(
    predictions == 1,
    "Yes",
    "No"
)


# 7. CREATE PREDICTION RESULTS

results = pd.DataFrame({
    "customerID": customer_ids,
    "Churn_Probability": np.round(probabilities, 4),
    "Predicted_Churn": churn_labels
})

results.to_csv(
    args.output,
    index=False
)

print("\n========== PREDICTION RESULTS ==========")
print(results.to_string(index=False))

print("\nPredictions saved successfully!")
print("Output file:", args.output)

print("\nTotal customers:", len(results))
print("Predicted churn:", (predictions == 1).sum())
print("Predicted no churn:", (predictions == 0).sum())

print("\nPREDICTION COMPLETED SUCCESSFULLY!")
