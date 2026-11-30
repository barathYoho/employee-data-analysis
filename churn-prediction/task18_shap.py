import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

print("\n========== SHAP CUSTOMER EXPLANATIONS ==========\n")

bundle = joblib.load("churn_model.joblib")

model = bundle["model"]
threshold = bundle["threshold"]

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.drop(columns=["customerID", "Churn"])

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Short", "Medium", "Long"]
)

df["spend_per_month"] = (
    df["TotalCharges"] / (df["tenure"] + 1)
)

service_columns = [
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
    df[service_columns] == "Yes"
).sum(axis=1)

df["month_to_month"] = (
    df["Contract"] == "Month-to-month"
).astype(int)

df["online_security"] = (
    df["OnlineSecurity"] == "Yes"
).astype(int)


feature_columns = bundle["feature_columns"]
X = df[feature_columns]

X_sample = X.iloc[:3].copy()


preprocessor = model.named_steps["preprocessing"]
xgb_model = model.named_steps["model"]

X_transformed = preprocessor.transform(X_sample)

feature_names = preprocessor.get_feature_names_out()

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_transformed)


Path("reports").mkdir(exist_ok=True)

probabilities = model.predict_proba(X_sample)[:, 1]
predictions = (probabilities >= threshold).astype(int)

results = []

print("Individual Customer Explanations\n")

for i in range(len(X_sample)):

    print(f"\nCustomer {i + 1}")
    print("-" * 40)

    prediction = "Yes" if predictions[i] == 1 else "No"

    print(f"Churn Probability: {probabilities[i]:.4f}")
    print(f"Predicted Churn: {prediction}")

    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        customer_values = values[i, :, 1]
    else:
        customer_values = values[i]

    top_indices = np.argsort(
        np.abs(customer_values)
    )[::-1][:5]

    for index in top_indices:

        feature = feature_names[index]
        impact = customer_values[index]

        direction = (
            "Increases churn"
            if impact > 0
            else "Reduces churn"
        )

        print(
            f"{feature}: {impact:.4f} ({direction})"
        )

        results.append({
            "Customer": i + 1,
            "Feature": feature,
            "SHAP_Value": impact,
            "Impact": direction
        })

    shap.plots.waterfall(
        shap_values[i],
        max_display=10,
        show=False
    )

    plt.title(f"Customer {i + 1} SHAP Explanation")
    plt.tight_layout()

    plt.savefig(
        f"reports/shap_customer_{i + 1}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/shap_explanations.csv",
    index=False
)

print("\nSHAP explanations saved successfully!")
print("Files created:")
print("- reports/shap_explanations.csv")
print("- reports/shap_customer_1.png")
print("- reports/shap_customer_2.png")
print("- reports/shap_customer_3.png")
