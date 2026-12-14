
import streamlit as st
import pandas as pd
import joblib
import json
from xgboost import XGBClassifier

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():

    preprocessor = joblib.load("preprocessor.pkl")

    model = XGBClassifier()
    model.load_model("xgb_model.json")

    with open("model_info.json", "r") as f:
        model_info = json.load(f)

    threshold = model_info["threshold"]
    features = model_info["features"]

    return preprocessor, model, threshold, features


preprocessor, model, threshold, features = load_model()

# -----------------------------
# Dashboard Header
# -----------------------------
st.title("📊 Customer Churn Prediction")
st.subheader("AI-Powered Customer Retention Dashboard")

st.write(
    "Predict whether a customer is likely to leave the company "
    "using Machine Learning."
)

st.divider()

# -----------------------------
# Customer Input Form
# -----------------------------
st.header("Enter Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1]
        )

        partner = st.selectbox(
            "Partner", ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.slider(
            "Tenure (Months)", 0, 72, 12
        )

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

    with col2:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    submit = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )

# -----------------------------
# Prediction
# -----------------------------
if submit:

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Match training feature order
    customer_data = customer_data[features]

    # Preprocess input
    processed_data = preprocessor.transform(customer_data)

    # Predict churn probability
    churn_probability = model.predict_proba(processed_data)[0][1]

    # Apply tuned threshold
    prediction = int(churn_probability >= threshold)

    # -----------------------------
    # Display Results
    # -----------------------------
    st.divider()
    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

        st.progress(float(churn_probability))

    with col2:

        if prediction == 1:

            st.error("⚠️ Customer is Likely to Churn")

            st.warning(
                "Retention Recommendation: Offer a loyalty discount, "
                "personalized service, or a long-term contract incentive."
            )

        else:

            st.success("✅ Customer is Likely to Stay")

            st.info(
                "Retention Recommendation: Maintain customer satisfaction "
                "through quality service and engagement."
            )

    st.caption(
        f"Prediction threshold: {threshold:.3f}"
    )
