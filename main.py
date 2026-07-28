from src.preprocessing import load_and_preprocess
import src.eda

from src.train import train_models
from src.evaluate import evaluate_models

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess(
    "data/Telco_customer_churn.xlsx"
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# Train models
models = train_models(X_train, y_train)

# Evaluate models
evaluate_models(models, X_test, y_test)