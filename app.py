import numpy as np
import pandas as pd
import joblib
import streamlit as st
import os

st.set_page_config(page_title="Productivity Analysis", page_icon="📈")

@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    encoder = joblib.load('encoder.pkl')
    encoder_two = joblib.load('endoder_two.pkl')
    # Normalize feature list
    if isinstance(features, (list, tuple, np.ndarray, pd.Index)):
        feature_list = list(features)
    elif isinstance(features, pd.DataFrame):
        feature_list = list(features.columns)
    else:
        feature_list = list(features) if hasattr(features, '__iter__') else []
    return model, scaler, feature_list, encoder, encoder_two

model, scaler, FEATURES, encoder, encoder_two = load_artifacts()

st.title("Productivity Analysis📈")
st.write("Predict your productivity score based on various factors.")

# Helper: ensure input columns match FEATURES exactly (add missing as 0, order correctly)
def align_features(df, feature_names):
    aligned = pd.DataFrame(index=df.index)
    for col in feature_names:
        if col in df.columns:
            aligned[col] = df[col]
        else:
            aligned[col] = 0
    # coerce numeric
    aligned = aligned.apply(pd.to_numeric, errors='coerce').fillna(0)
    return aligned[feature_names]

# Helper: high-level preprocessing wrapper applying encoders and one-hots
# Assumptions based on provided snippet: Education uses encoder_two (likely LabelEncoder/Ordinal), Gender one-hot with drop_first
# Any additional categorical expansions (like Department_) must already exist in FEATURES; we add zeros for missing one-hot cols via align_features

def preprocess_inputs(raw_dict):
    df = pd.DataFrame([raw_dict])
    # Gender: one-hot to match potential Gender_Female/Gender_Male, using pandas get_dummies
    if 'Gender' in df.columns:
        df = pd.get_dummies(df, columns=['Gender'], prefix='Gender', drop_first=True)
    # Education: transform via encoder_two if provided
    if 'Education' in df.columns:
        try:
            df['Education'] = encoder_two.transform(df['Education'])
        except Exception:
            # If categories not seen, try mapping; unseen get max code
            if hasattr(encoder_two, 'classes_'):
                mapping = {c:i for i,c in enumerate(list(encoder_two.classes_))}
                df['Education'] = df['Education'].map(mapping).fillna(len(mapping)).astype(int)
            else:
                # fallback: ordinal map
                edu_order = {"High School":0, "Bachelor's":1, "Master's":2, "PhD":3}
                df['Education'] = df['Education'].map(edu_order).fillna(0).astype(int)
    # Work_Env: optional one-hot if present
    if 'Work_Env' in df.columns:
        df = pd.get_dummies(df, columns=['Work_Env'], prefix='Work_Env', drop_first=False)
    # Align to model features
    df_aligned = align_features(df, FEATURES)
    # Scale
    X_scaled = scaler.transform(df_aligned)
    return df_aligned, X_scaled

with st.form("input_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", min_value=18, max_value=60, value=25)
        gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
        education = st.selectbox("Education Level", options=["High School", "Bachelor's", "Master's", "PhD"])
        experience = st.slider("Years of Experience", min_value=0, max_value=30, value=1)
        hours_worked = st.slider("Average Hours Worked per Week", min_value=0, max_value=168, value=40)
        sleep_hours = st.slider("Average Sleep Hours per Night", min_value=0, max_value=24, value=7)
        exercise_freq = st.slider("Exercise Frequency (times per week)", min_value=0, max_value=14, value=3)
        stress_level = st.slider("Stress Level (1-10)", min_value=1, max_value=10, value=5)
    with col2:
        diet_quality = st.slider("Diet Quality (1-10)", min_value=1, max_value=10, value=6)
        work_env = st.selectbox("Work Environment", options=["Onsite", "Remote", "Hybrid"]) 
        commute_time = st.slider("Commute Time (minutes)", min_value=0, max_value=300, value=30)
        social_interaction = st.slider("Social Interaction (1-10)", min_value=1, max_value=10, value=5)
        mental_health = st.slider("Mental Health (1-10)", min_value=1, max_value=10, value=7)
        physical_health = st.slider("Physical Health (1-10)", min_value=1, max_value=10, value=7)
        hobbies = st.slider("Hobbies (hours per week)", min_value=0, max_value=84, value=4)
    submitted = st.form_submit_button("Predict Productivity")

if submitted:
    raw_inputs = {
        'Age': age,
        'Gender': gender,
        'Education': education,
        'Experience': experience,
        'Hours_Worked': hours_worked,
        'Sleep_Hours': sleep_hours,
        'Exercise_Freq': exercise_freq,
        'Stress_Level': stress_level,
        'Diet_Quality': diet_quality,
        'Work_Env': work_env,
        'Commute_Time': commute_time,
        'Social_Interaction': social_interaction,
        'Mental_Health': mental_health,
        'Physical_Health': physical_health,
        'Hobbies': hobbies
    }
    X_df, X_scaled = preprocess_inputs(raw_inputs)
    pred = model.predict(X_scaled)
    st.success("Predicted Productivity Score: " + str(round(float(pred[0]), 2)))
    with st.expander("Show processed features"):
        st.dataframe(X_df.head(1))

