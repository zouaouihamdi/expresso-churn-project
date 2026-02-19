import streamlit as st
import pandas as pd
import joblib

model = joblib.load("expresso_model.pkl")

st.title("Expresso Churn Prediction")
st.write("Enter customer information to predict churn (0 = No churn, 1 = Churn)")

cols = [
    "REGION", "TENURE", "MONTANT", "FREQUENCE_RECH", "REVENUE", "ARPU_SEGMENT",
    "FREQUENCE", "DATA_VOLUME", "ON_NET", "ORANGE", "TIGO", "ZONE1", "ZONE2",
    "MRG", "REGULARITY", "TOP_PACK", "FREQ_TOP_PACK"
]

st.subheader("Inputs")

inputs = {}

inputs["REGION"] = st.text_input("REGION", "DAKAR")
inputs["TENURE"] = st.number_input("TENURE", min_value=0.0, value=12.0)
inputs["MONTANT"] = st.number_input("MONTANT", min_value=0.0, value=0.0)
inputs["FREQUENCE_RECH"] = st.number_input("FREQUENCE_RECH", min_value=0.0, value=0.0)
inputs["REVENUE"] = st.number_input("REVENUE", min_value=0.0, value=0.0)
inputs["ARPU_SEGMENT"] = st.number_input("ARPU_SEGMENT", min_value=0.0, value=0.0)
inputs["FREQUENCE"] = st.number_input("FREQUENCE", min_value=0.0, value=0.0)
inputs["DATA_VOLUME"] = st.number_input("DATA_VOLUME", min_value=0.0, value=0.0)
inputs["ON_NET"] = st.number_input("ON_NET", min_value=0.0, value=0.0)
inputs["ORANGE"] = st.number_input("ORANGE", min_value=0.0, value=0.0)
inputs["TIGO"] = st.number_input("TIGO", min_value=0.0, value=0.0)
inputs["ZONE1"] = st.number_input("ZONE1", min_value=0.0, value=0.0)
inputs["ZONE2"] = st.number_input("ZONE2", min_value=0.0, value=0.0)
inputs["MRG"] = st.text_input("MRG", "YES")
inputs["REGULARITY"] = st.number_input("REGULARITY", min_value=0, value=0, step=1)
inputs["TOP_PACK"] = st.text_input("TOP_PACK", "Unknown")
inputs["FREQ_TOP_PACK"] = st.number_input("FREQ_TOP_PACK", min_value=0.0, value=0.0)

if st.button("Predict"):
    row = pd.DataFrame([inputs], columns=cols)
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0][1]

    st.write(f"Churn probability: {proba:.2f}")

    if pred == 1:
        st.error("Prediction: CHURN (customer likely to leave)")
    else:
        st.success("Prediction: NO CHURN (customer likely to stay)")
