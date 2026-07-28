import joblib


def load_model():
    """Load the trained model."""
    return joblib.load("models/churn_model.pkl")


def predict(model, X):
    """
    Predict churn for preprocessed data.
    """
    prediction = model.predict(X)
    probability = model.predict_proba(X)

    return prediction, probability