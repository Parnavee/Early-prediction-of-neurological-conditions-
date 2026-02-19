import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="Neurological Disease Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        margin-top: 20px;
        background-color: white;
    }
    </style>
""", unsafe_allow_html=True)

# Helper Functions
@st.cache_resource
def load_models():
    models = {}
    scalers = {}
    encoders = {}
    
    try:
        # Parkinson's
        models['parkinsons'] = joblib.load("models/parkinsons_model.pkl")
        scalers['parkinsons'] = joblib.load("models/parkinsons_scaler.pkl")
        encoders['parkinsons_gender'] = joblib.load("models/parkinsons_le_gender.pkl")
        
        # Alzheimer's
        models['alzheimers'] = joblib.load("models/alzheimers_model.pkl")
        scalers['alzheimers'] = joblib.load("models/alzheimers_scaler.pkl")
        encoders['alzheimers_gender'] = joblib.load("models/alzheimers_le_gender.pkl")
        encoders['alzheimers_sleep'] = joblib.load("models/alzheimers_le_sleep_quality.pkl")
        encoders['alzheimers_depression'] = joblib.load("models/alzheimers_le_depression_level.pkl")
        encoders['alzheimers_history'] = joblib.load("models/alzheimers_le_family_history.pkl")
        
        # Epilepsy
        models['epilepsy'] = joblib.load("models/epilepsy_model.pkl")
        scalers['epilepsy'] = joblib.load("models/epilepsy_scaler.pkl")
        encoders['epilepsy_gender'] = joblib.load("models/epilepsy_le_gender.pkl")
        encoders['epilepsy_stress'] = joblib.load("models/epilepsy_le_trigger_stress.pkl")
        encoders['epilepsy_sleep_dep'] = joblib.load("models/epilepsy_le_sleep_deprivation.pkl")
        encoders['epilepsy_meds'] = joblib.load("models/epilepsy_le_medication_adherence.pkl")
        encoders['epilepsy_injury'] = joblib.load("models/epilepsy_le_brain_injury_history.pkl")
        
        return models, scalers, encoders
    except FileNotFoundError:
        return None, None, None

models, scalers, encoders = load_models()

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/brain--v1.png", width=100)
    st.title("NeuroPredict")
    st.info("Early Detection System")
    
    navigation = st.radio("Navigate to:", 
        ["Home", "Parkinson's Disease", "Alzheimer's Disease", "Epilepsy"])
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("This tool uses advanced machine learning models to predict the likelihood of neurological conditions based on clinical data.")

if models is None and navigation != "Home":
    st.error("Models not found! Please run the training script first.")
    st.stop()

# Home Page
if navigation == "Home":
    st.title("Neurological Condition Prediction System")
    st.markdown("""
    Welcome to the NeuroPredict platform. This application allows for the early detection risk assessment of three major neurological conditions:
    
    ### 🧠 Supported Conditions
    
    **1. Parkinson's Disease**
    *   Analyzes voice parameters, motor symptoms, and age.
    
    **2. Alzheimer's Disease**
    *   Evaluates cognitive scores, daily activity, and brain volume.
    
    **3. Epilepsy**
    *   Assesses EEG readings and seizure history.
    
    ### 👈 How to use
    Select a disease from the sidebar to begin the assessment. Fill in the patient details and click 'Predict'.
    """)

# Parkinson's Page
elif navigation == "Parkinson's Disease":
    st.title("Parkinson's Disease Risk Assessment")
    
    with st.form("parkinsons_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", 1, 100, 60)
            gender = st.selectbox("Gender", ["Male", "Female"])
            tremor = st.slider("Tremor Score", 0, 10, 0)
            rigidity = st.slider("Rigidity Score", 0, 10, 0)
            bradykinesia = st.slider("Bradykinesia Score", 0, 10, 0)
            
        with col2:
            voice_freq = st.number_input("Voice Frequency (Hz)", 50.0, 300.0, 150.0)
            voice_jitter = st.number_input("Voice Jitter", 0.0, 1.0, 0.05)
            voice_shimmer = st.number_input("Voice Shimmer", 0.0, 1.0, 0.05)
            posture = st.slider("Posture Instability", 0, 10, 0)
            dopamine = st.number_input("Dopamine Level", 0.0, 100.0, 50.0)
            
        submit = st.form_submit_button("Predict Parkinson's Risk")
        
    if submit:
        # Preprocess
        gender_encoded = encoders['parkinsons_gender'].transform([gender])[0]
        features = np.array([[age, gender_encoded, tremor, rigidity, bradykinesia, 
                              voice_freq, voice_jitter, voice_shimmer, posture, dopamine]])
        features_scaled = scalers['parkinsons'].transform(features)
        
        # Predict
        prediction = models['parkinsons'].predict(features_scaled)[0]
        proba = models['parkinsons'].predict_proba(features_scaled)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.error(f"High Risk Detected (Probability: {proba:.2%})")
            st.warning("Please consult a specialist immediately.")
        else:
            st.success(f"Low Risk Detected (Probability: {proba:.2%})")

# Alzheimer's Page
elif navigation == "Alzheimer's Disease":
    st.title("Alzheimer's Disease Risk Assessment")
    
    with st.form("alzheimers_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", 1, 100, 70)
            gender = st.selectbox("Gender", ["Male", "Female"])
            education = st.number_input("Years of Education", 0, 30, 12)
            memory = st.slider("Memory Score", 0, 100, 50)
            cognitive = st.slider("Cognitive Score", 0, 100, 50)
            mmse = st.number_input("MMSE Score", 0, 30, 25)
            
        with col2:
            daily_activity = st.slider("Daily Activity Score", 0, 100, 50)
            sleep = st.selectbox("Sleep Quality", ["Good", "Poor"])
            depression = st.selectbox("Depression Level", ["Low", "High"])
            brain_vol = st.number_input("Brain Volume", 800.0, 1800.0, 1200.0)
            history = st.selectbox("Family History", ["No", "Yes"])
            
        submit = st.form_submit_button("Predict Alzheimer's Risk")
        
    if submit:
        # Preprocess
        gender_enc = encoders['alzheimers_gender'].transform([gender])[0]
        sleep_enc = encoders['alzheimers_sleep'].transform([sleep])[0]
        dep_enc = encoders['alzheimers_depression'].transform([depression])[0]
        hist_enc = encoders['alzheimers_history'].transform([history])[0]
        
        features = np.array([[age, gender_enc, education, memory, cognitive, mmse, 
                              daily_activity, sleep_enc, dep_enc, brain_vol, hist_enc]])
        features_scaled = scalers['alzheimers'].transform(features)
        
        # Predict
        prediction = models['alzheimers'].predict(features_scaled)[0]
        proba = models['alzheimers'].predict_proba(features_scaled)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.error(f"High Risk Detected (Probability: {proba:.2%})")
            st.warning("Please consult a specialist immediately.")
        else:
            st.success(f"Low Risk Detected (Probability: {proba:.2%})")

# Epilepsy Page
elif navigation == "Epilepsy":
    st.title("Epilepsy Risk Assessment")
    
    with st.form("epilepsy_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", 1, 100, 30)
            gender = st.selectbox("Gender", ["Male", "Female"])
            eeg_alpha = st.number_input("EEG Alpha", 0.0, 200.0, 50.0)
            eeg_beta = st.number_input("EEG Beta", 0.0, 200.0, 50.0)
            eeg_gamma = st.number_input("EEG Gamma", 0.0, 200.0, 50.0)
            
        with col2:
            seizure_freq = st.number_input("Seizure Frequency", 0, 50, 0)
            seizure_dur = st.number_input("Seizure Duration (s)", 0, 600, 0)
            stress = st.selectbox("Trigger: Stress", ["No", "Yes"])
            sleep_dep = st.selectbox("Sleep Deprivation", ["No", "Yes"])
            meds = st.selectbox("Medication Adherence", ["Good", "Poor"])
            injury = st.selectbox("Brain Injury History", ["No", "Yes"])
            
        submit = st.form_submit_button("Predict Epilepsy Risk")
        
    if submit:
        # Preprocess
        gender_enc = encoders['epilepsy_gender'].transform([gender])[0]
        stress_enc = encoders['epilepsy_stress'].transform([stress])[0]
        sleep_enc = encoders['epilepsy_sleep_dep'].transform([sleep_dep])[0]
        meds_enc = encoders['epilepsy_meds'].transform([meds])[0]
        injury_enc = encoders['epilepsy_injury'].transform([injury])[0]
        
        features = np.array([[age, gender_enc, eeg_alpha, eeg_beta, eeg_gamma, 
                              seizure_freq, seizure_dur, stress_enc, sleep_enc, 
                              meds_enc, injury_enc]])
        features_scaled = scalers['epilepsy'].transform(features)
        
        # Predict
        prediction = models['epilepsy'].predict(features_scaled)[0]
        proba = models['epilepsy'].predict_proba(features_scaled)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.error(f"High Risk Detected (Probability: {proba:.2%})")
            st.warning("Please consult a specialist immediately.")
        else:
            st.success(f"Low Risk Detected (Probability: {proba:.2%})")
