import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(filepath):

    # Load dataset
    df = pd.read_excel(filepath)

    # Drop unnecessary columns
    drop_cols = [
        "CustomerID",
        "Count",
        "Country",
        "State",
        "City",
        "Zip Code",
        "Lat Long",
        "Latitude",
        "Longitude",
        "Churn Label",
        "Churn Reason"
    ]

    df.drop(columns=drop_cols, inplace=True)

    # Convert Total Charges
    df["Total Charges"] = pd.to_numeric(
        df["Total Charges"],
        errors="coerce"
    )

    df["Total Charges"] = df["Total Charges"].fillna(
        df["Total Charges"].median()
    )

    # Features and Target
    X = df.drop("Churn Value", axis=1)
    y = df["Churn Value"]

    # One-Hot Encode categorical columns
    X = pd.get_dummies(X, drop_first=True)

    # Save feature names BEFORE scaling
    feature_names = X.columns.tolist()

    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Save scaler and feature names
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test