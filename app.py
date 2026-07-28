import streamlit as st
import joblib
from src.preprocessing import load_and_preprocess

# Page Configuration

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load Model

model = joblib.load("models/churn_model.pkl")

X_train, X_test, y_train, y_test = load_and_preprocess(
    "data/Telco_customer_churn.xlsx"
)

# Sidebar

st.sidebar.title("📊 Customer Churn Prediction")

st.sidebar.markdown("---")

st.sidebar.success("""
### Machine Learning Project

**Model Used**
- Random Forest

**Dataset**
- IBM Telco Customer Churn

**Accuracy**
- 93.04%

**Language**
- Python

**Libraries**
- Scikit-Learn
- Pandas
- Streamlit
""")

st.sidebar.markdown("---")

customer_index = st.sidebar.slider(
    "Select Test Customer",
    0,
    len(X_test) - 1,
    0
)

# Header

st.title("📊 Customer Churn Prediction System")

st.write(
    "Predict whether a telecom customer is likely to churn using a trained Machine Learning model."
)

st.markdown("---")

# Model Performance

st.subheader("📈 Model Performance")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Accuracy", "93.04%")

with c2:
    st.metric("Precision", "87.30%")

with c3:
    st.metric("Recall", "86.36%")

with c4:
    st.metric("F1 Score", "86.83%")

st.markdown("---")

# Dataset Summary

st.subheader("📂 Dataset Summary")

d1, d2, d3 = st.columns(3)

with d1:
    st.metric("Customers", "7043")

with d2:
    st.metric("Features", "32")

with d3:
    st.metric("Best Model", "Random Forest")

st.markdown("---")

# Prediction Section

left, right = st.columns([1, 1])

with left:

    st.subheader("Selected Customer")

    st.info(f"Customer Index : {customer_index}")

    st.write(
        "Choose a customer from the sidebar and click Predict."
    )

with right:

    st.subheader("Prediction")

    if st.button("🔍 Predict Churn"):

        customer = X_test[customer_index:customer_index+1]

        prediction = model.predict(customer)[0]

        probability = model.predict_proba(customer)[0]

        st.markdown("### Prediction Result")

        if prediction == 1:

            st.error("⚠️ Customer is likely to CHURN")

        else:

            st.success("Customer is NOT likely to CHURN")

        st.markdown("### Churn Probability")

        st.progress(float(probability[1]))

        st.metric(
            "Churn Probability",
            f"{probability[1]*100:.2f}%"
        )

        st.metric(
            "No Churn Probability",
            f"{probability[0]*100:.2f}%"
        )

st.markdown("---")

# Project Information

with st.expander(" Project Information"):

    st.write("""
### Customer Churn Prediction

This project predicts whether a telecom customer is likely to leave the company using Machine Learning.

### Models Trained

- Logistic Regression
- Decision Tree
- Random Forest

### Best Model

Random Forest

Accuracy : **93.04%**

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Matplotlib
- Streamlit

### Workflow

1. Data Cleaning
2. Feature Engineering
3. Exploratory Data Analysis
4. Model Training
5. Model Evaluation
6. Prediction
7. Web Application
""")

# Footer

st.markdown("---")

st.caption(
    "Developed by Omkar Yeram | Machine Learning Internship Project | 2026"
)