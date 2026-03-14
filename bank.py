import os,warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hide TensorFlow info/warning logs
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# ----------------------------
# PAGE SETTINGS
# ----------------------------
st.set_page_config(page_title="Bank Customer Churn Analyzer", layout="wide")

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.title("🏦 Customer Info Panel")
st.sidebar.info("""
This dashboard helps analyze whether a bank customer may discontinue their services.

*Includes:*
- Demographics  
- Banking Behavior  
- Account Activity  

*Steps:*
1. Enter customer data  
2. Click “Check Churn Possibility”  
3. View insights & suggestions
""")

# ----------------------------
# PAGE TITLE
# ----------------------------
st.markdown("<h2 style='text-align:center; color:#1F77B4;'>🔍 Bank Customer Churn Analyzer</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Predict customer loyalty and identify potential churn risk.</p>", unsafe_allow_html=True)
st.write("")

# ----------------------------
# LOAD ENCODERS, SCALER, MODEL
# ----------------------------
with open("label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("onehot_encoder_geo.pkl", "rb") as file:
    onehot_encoder_geo = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# ✅ Load trained model once and cache it (prevents crash on + / –)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.h5", compile=False)

model = load_model()

# ----------------------------
# INPUT FORM
# ----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("👤 Personal Info")
    geography = st.selectbox("🌍 Select Country", onehot_encoder_geo.categories_[0])
    gender = st.selectbox("⚧ Gender", label_encoder_gender.classes_)
    age = st.slider("🎂 Age", 18, 93, 30)
    credit_score = st.slider("💳 Credit Score", 300, 850, 650)

with col2:
    st.subheader("🏦 Account Details")
    balance = st.number_input("💰 Account Balance", min_value=0.0, max_value=250898.09, value=100000.0, step=100.0)
    estimated_salary = st.number_input("💵 Estimated Salary", min_value=11.58, max_value=199992.48, value=85000.0, step=100.0)
    tenure = st.slider("📅 Years with Bank", 0, 10, 3)
    num_of_products = st.slider("🛍 No. of Products", 1, 4, 1)

# ----------------------------
# BANKING DETAILS SECTION (Collapsible)
# ----------------------------
with st.expander("💼 Banking Details", expanded=False):
    st.write("Select banking preferences below:")

    has_cr_card_display = st.radio("💳 Credit Card Holder", ["Yes", "No"], horizontal=True)
    is_active_member_display = st.radio("✅ Active Customer", ["Yes", "No"], horizontal=True)

# Convert Yes/No → numeric values
has_cr_card = 1 if has_cr_card_display == "Yes" else 0
is_active_member = 1 if is_active_member_display == "Yes" else 0

# ----------------------------
# PREPARE INPUT DATA
# ----------------------------
input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [label_encoder_gender.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "EstimatedSalary": [estimated_salary]
})

# Encode Geography properly (with column name)

geo_encoded = onehot_encoder_geo.transform(pd.DataFrame([[geography]], columns=["Geography"])).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
)

input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# scale and ensure dtype consistency
input_data_scaled = scaler.transform(input_data).astype("float32")

# ----------------------------
# BLUE PREDICT BUTTON
# ----------------------------
st.markdown("---")
button_style = """
    <style>
    div.stButton > button:first-child {
        background-color: #1F77B4;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }
    div.stButton > button:hover {
        background-color: #155b8a;
        color: white;
    }
    </style>
"""
st.markdown(button_style, unsafe_allow_html=True)

predict_btn = st.button("🚀 Check Churn Possibility", use_container_width=True)

if predict_btn:
    prediction = model.predict(input_data_scaled)
    churn_prob = float(prediction[0][0])
    retention_prob = 1 - churn_prob

    # ----------------------------
    # RESULT SECTION
    # ----------------------------
    st.markdown("## 📊 Prediction Summary")

    st.write(f"*Churn Likelihood:* {churn_prob*100:.1f}%")
    st.write(f"*Retention Chance:* {retention_prob*100:.1f}%")

    # RISK LEVEL
    if churn_prob > 0.7:
        risk = "HIGH"
        color = "#ff4d4d"
    elif churn_prob > 0.4:
        risk = "MEDIUM"
        color = "#ffb84d"
    else:
        risk = "LOW"
        color = "#4CAF50"

    st.markdown(f"""
    <div style='background-color:#f9f9f9; padding:15px; border-radius:10px;'>
        <h4>🧭 Risk Level: <span style='color:{color};'>{risk}</span></h4>
    </div>
    """, unsafe_allow_html=True)

    # ----------------------------
    # SUGGESTIONS
    # ----------------------------
    if risk == "LOW":
        st.success("✅ Stable Relationship: Keep up the good service!")
        st.markdown("""
        *Suggestions to Maintain Loyalty:*
        - Continue quality engagement and service  
        - Regular feedback & satisfaction checks  
        - Encourage multi-product usage  
        - Build long-term trust
        """)
    elif risk == "MEDIUM":
        st.warning("⚠ Moderate Risk: Customer might be reconsidering options.")
        st.markdown("""
        *Suggestions to Reduce Risk:*
        - Offer loyalty programs  
        - Communicate personalized offers  
        - Strengthen relationship through support calls  
        - Monitor product usage trends
        """)
    else:
        st.error("🚨 High Risk: Customer likely to churn soon!")
        st.markdown("""
        *Immediate Actions:*
        - Investigate dissatisfaction causes  
        - Assign relationship manager follow-up  
        - Provide financial incentives  
        - Reduce friction in services
        """)

    # ----------------------------
    # RISK FACTORS (EXAMPLES)
    # ----------------------------
    st.markdown("## 📉 Key Risk Indicators")
    risk_factors = []
    if credit_score < 500:
        risk_factors.append(f"💳 Low Credit Score ({credit_score}) — Financial instability risk.")
    if num_of_products == 1:
        risk_factors.append("📦 Single Product — Low service engagement.")
    if not is_active_member:
        risk_factors.append("⚙ Inactive Account — Low activity detected.")
    if len(risk_factors) == 0:
        risk_factors.append("✅ No major risk factors detected.")

    for rf in risk_factors:
        st.markdown(f"- {rf}")

st.markdown("---")
st.markdown("""
<p style='text-align:center; color:gray;'>
<strong>Built and Trained by <span style='color:#1F77B4;'>Eman Abbas</span></strong> AI-Powered Customer Churn Model.
</p>
""", unsafe_allow_html=True)

