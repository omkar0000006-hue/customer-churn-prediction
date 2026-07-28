import os
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)


def evaluate_models(models, X_test, y_test):

    best_accuracy = 0
    best_model = None
    best_name = ""

    report = []

    for name, model in models.items():

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print("\n" + "="*50)
        print(name)
        print("="*50)
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")

        report.append(
            f"{name}\n"
            f"Accuracy : {accuracy:.4f}\n"
            f"Precision: {precision:.4f}\n"
            f"Recall   : {recall:.4f}\n"
            f"F1 Score : {f1:.4f}\n\n"
        )

        cm = confusion_matrix(y_test, y_pred)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()

        plt.title(name)
        plt.savefig(
            f"reports/figures/{name.lower().replace(' ','_')}_cm.png"
        )
        plt.close()

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name

    with open("reports/performance_report.txt", "w") as f:
        f.writelines(report)

    joblib.dump(best_model, "models/churn_model.pkl")

    print("\n" + "="*50)
    print(f"Best Model: {best_name}")
    print(f"Accuracy : {best_accuracy:.4f}")
    print("Model Saved Successfully!")