import os
import pandas as pd
import matplotlib.pyplot as plt

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# Load dataset
df = pd.read_excel("data/Telco_customer_churn.xlsx")

# Data Overview
print("\nDataset Shape:", df.shape)
print("\nColumns:")
print(df.columns)

# Churn Distribution
plt.figure(figsize=(6,4))
df["Churn Label"].value_counts().plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("reports/figures/churn_distribution.png")
plt.close()

# Contract Type Distribution
plt.figure(figsize=(6,4))
df["Contract"].value_counts().plot(kind="bar")
plt.title("Contract Types")
plt.xlabel("Contract")
plt.ylabel("Customers")
plt.tight_layout()
plt.savefig("reports/figures/contract_distribution.png")
plt.close()

# Monthly Charges Distribution
plt.figure(figsize=(7,4))
plt.hist(df["Monthly Charges"], bins=30)
plt.title("Monthly Charges Distribution")
plt.xlabel("Monthly Charges")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/figures/monthly_charges_hist.png")
plt.close()

# Tenure Distribution
plt.figure(figsize=(7,4))
plt.hist(df["Tenure Months"], bins=30)
plt.title("Customer Tenure Distribution")
plt.xlabel("Tenure (Months)")
plt.ylabel("Customers")
plt.tight_layout()
plt.savefig("reports/figures/tenure_distribution.png")
plt.close()

print("\nEDA Completed Successfully!")
print("Charts saved in reports/figures/")