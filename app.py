import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="AI Customer Churn Predictor",
    layout="wide"
)

st.title(" AI Customer Churn Predictor")

THRESHOLD = 0.5


@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model_final.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

model, scaler = load_artifacts()


num_cols = [
    'Age', 'Tenure', 'Usage Frequency',
    'Support Calls', 'Payment Delay',
    'Total Spend', 'Last Interaction'
]

categorical_cols = [
    'Gender', 'Subscription Type', 'Contract Length'
]


def preprocess_input(df):
    df = df.copy()

   
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    
    try:
        train_cols = model.feature_names_in_
        df = df.reindex(columns=train_cols, fill_value=0)
    except:
        pass

    
    df[num_cols] = scaler.transform(df[num_cols])

    return df


tab1, tab2 = st.tabs([" Single Prediction", " Bulk CSV"])


with tab1:
    st.subheader("Single Customer Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 100, 30)
        tenure = st.number_input("Tenure", 0, 100, 12)
        usage = st.number_input("Usage Frequency", 0, 100, 10)

    with col2:
        support_calls = st.number_input("Support Calls", 0, 50, 1)
        payment_delay = st.number_input("Payment Delay", 0, 100, 5)
        total_spend = st.number_input("Total Spend", 0.0, 100000.0, 500.0)

    with col3:
        last_interaction = st.number_input("Last Interaction", 0, 365, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        subscription = st.selectbox(
            "Subscription Type",
            ["Basic", "Standard", "Premium"]
        )
        contract = st.selectbox(
            "Contract Length",
            ["Monthly", "Quarterly", "Annual"]
        )

    if st.button("Predict Churn"):
        input_df = pd.DataFrame([{
            "Age": age,
            "Tenure": tenure,
            "Usage Frequency": usage,
            "Support Calls": support_calls,
            "Payment Delay": payment_delay,
            "Total Spend": total_spend,
            "Last Interaction": last_interaction,
            "Gender": gender,
            "Subscription Type": subscription,
            "Contract Length": contract
        }])

        processed = preprocess_input(input_df)
        prob = model.predict_proba(processed)[0, 1]
        pred = int(prob > THRESHOLD)

        st.subheader("Prediction Result")

        if pred == 1:
            st.error(f" High Churn Risk (Probability: {prob:.2f})")
        else:
            st.success(f" Low Churn Risk (Probability: {prob:.2f})")


with tab2:
    st.subheader("Bulk Prediction via CSV")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            st.write("Preview")
            st.dataframe(df.head())

            df_input = preprocess_input(df)

            probs = model.predict_proba(df_input)[:, 1]
            preds = (probs > THRESHOLD).astype(int)

            result_df = df.copy()
            result_df["Churn_Probability"] = probs
            result_df["Churn_Prediction"] = preds

            st.subheader("Results")
            st.dataframe(result_df.head(20))

            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download Predictions",
                csv,
                "churn_predictions.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.info("Upload a CSV file to begin.")