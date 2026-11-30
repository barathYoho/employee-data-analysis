
# Task 1: Data and Exploratory Data Analysis
# Project: Customer Churn Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


# 1. Load the dataset

file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("\n========== CUSTOMER CHURN ANALYSIS ==========")

print("\nDataset loaded successfully!")

print("\nFirst Five Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


# 2. Check dataset information

print("\n========== DATASET INFORMATION ==========")

print("\nData Types:")
print(df.dtypes)

print("\nDataset Details:")
df.info()


# 3. Check missing values

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())


# TotalCharges contains some blank values.
# Convert this column into numeric format.

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

print("\nMissing Values After Conversion:")
print(df.isnull().sum())


# 4. Check duplicate records

print("\n========== DUPLICATE RECORDS ==========")

duplicate_count = df.duplicated().sum()

print("Total Duplicate Rows:", duplicate_count)


# 5. Remove customer ID

# CustomerID is only an identifier.
# It does not provide useful information for prediction.

df = df.drop(columns=["customerID"])


# 6. Separate features and target

X = df.drop(columns=["Churn"])
y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})


# 7. Split training and testing data

# Keep 20% of the data for final testing.
# The test data will not be used during EDA.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\n20% test data has been kept separate.")


# 8. Check class balance

print("\n========== CHURN CLASS BALANCE ==========")

churn_count = y_train.value_counts()

print("\nCustomer Count:")
print(churn_count.rename({
    0: "No Churn",
    1: "Churn"
}))

print("\nCustomer Percentage:")
print(
    (y_train.value_counts(normalize=True) * 100)
    .rename({
        0: "No Churn",
        1: "Churn"
    })
    .round(2)
)


# Create a separate training DataFrame for EDA

train_df = X_train.copy()
train_df["Churn"] = y_train


# 9. Set chart style

sns.set_theme(style="whitegrid")

import os

os.makedirs("reports/figures", exist_ok=True)


# 10. Chart 1 - Customer Churn Distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    data=train_df,
    x="Churn",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")
plt.xticks([0, 1], ["No Churn", "Churn"])

plt.tight_layout()

plt.savefig(
    "reports/figures/01_churn_distribution.png"
)

plt.show()


# 11. Chart 2 - Churn by Contract Type

plt.figure(figsize=(8, 5))

sns.barplot(
    data=train_df,
    x="Contract",
    y="Churn",
    hue="Contract",
    estimator="mean",
    errorbar=None,
    palette="Set2",
    legend=False
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate")

plt.tight_layout()

plt.savefig(
    "reports/figures/02_churn_by_contract.png"
)

plt.show()


# 12. Chart 3 - Churn by Customer Tenure

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=train_df,
    x="Churn",
    y="tenure",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Customer Tenure and Churn")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Tenure (Months)")
plt.xticks([0, 1], ["No Churn", "Churn"])

plt.tight_layout()

plt.savefig(
    "reports/figures/03_churn_by_tenure.png"
)

plt.show()


# 13. Chart 4 - Churn by Monthly Charges

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=train_df,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn",
    palette="Set2",
    legend=False
)

plt.title("Monthly Charges and Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.xticks([0, 1], ["No Churn", "Churn"])

plt.tight_layout()

plt.savefig(
    "reports/figures/04_churn_by_monthly_charges.png"
)

plt.show()


# 14. Chart 5 - Churn by Internet Service

plt.figure(figsize=(8, 5))

sns.barplot(
    data=train_df,
    x="InternetService",
    y="Churn",
    hue="InternetService",
    estimator="mean",
    errorbar=None,
    palette="Set2",
    legend=False
)

plt.title("Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Rate")

plt.tight_layout()

plt.savefig(
    "reports/figures/05_churn_by_internet_service.png"
)

plt.show()


# 15. EDA Summary

print("\n========== EDA SUMMARY ==========")

print("\nChurn Rate by Contract Type:")

print(
    train_df.groupby("Contract", observed=True)["Churn"]
    .mean()
    .mul(100)
    .round(2)
)

print("\nAverage Tenure by Churn:")

print(
    train_df.groupby("Churn")["tenure"]
    .mean()
    .round(2)
)

print("\nAverage Monthly Charges by Churn:")

print(
    train_df.groupby("Churn")["MonthlyCharges"]
    .mean()
    .round(2)
)

print("\nChurn Rate by Internet Service:")

print(
    train_df.groupby("InternetService", observed=True)["Churn"]
    .mean()
    .mul(100)
    .round(2)
)


# 16. Project Assumptions

print("\n========== PROJECT ASSUMPTIONS ==========")

print("""
1. The Churn column is the target variable.
2. CustomerID is removed because it is only an identifier.
3. The dataset contains customer information that is
   available before the churn prediction is made.
4. Missing TotalCharges values will be handled during
   the preprocessing stage.
5. The dataset may contain an imbalance between
   customers who leave and customers who stay.
""")


# 17. Metric Selection

print("\n========== METRIC SELECTION ==========")

print("""
Selected Metric: F1-Score

F1-score is selected because the churn dataset
may contain imbalanced classes.

Precision helps reduce incorrect churn predictions,
while recall helps identify customers who may leave.

F1-score balances both precision and recall,
making it suitable for this customer churn project.
""")


# 18. Final Message

print("\n========== TASK 1 COMPLETED ==========")

print("Dataset analysis completed successfully!")

print("Five EDA charts generated successfully!")

print("Charts saved inside reports/figures/")

print("Training and testing data separated successfully.")
