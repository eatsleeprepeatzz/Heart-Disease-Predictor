import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page config and custom style
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.markdown("""
    <style>
        body {
            background-color: maroon;
        }
        .stApp {
            background-color: maroon;
            color: white;
        }
        .stButton>button {
            background-color: #ff4b4b;
            color: white;
            font-weight: bold;
            border-radius: 5px;
            padding: 10px 20px;
        }
        h1, h2, h3, label, .stTextInput>label {
            color: white !important;
        }
    </style>
""", unsafe_allow_html=True)

# Load model and encoders
model = joblib.load("best_random_forest_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# Title and heart image
st.title("🫀 Heart Disease Prediction App")

st.image("https://cdn.pixabay.com/photo/2017/01/31/20/14/heart-2026421_1280.png", width=120)

# Form inputs
with st.form("predict_form"):
    st.subheader("Enter Patient Details")
    
    Age = st.number_input('Age', min_value=1, max_value=120, value=30)
    Gender = st.selectbox('Gender', label_encoders['Gender'].classes_)
    Blood_Pressure = st.number_input('Blood Pressure', value=120.0)
    Cholesterol_Level = st.number_input('Cholesterol Level', value=200.0)
    Exercise_Habits = st.selectbox('Exercise Habits', label_encoders['Exercise Habits'].classes_)
    Smoking = st.selectbox('Smoking', label_encoders['Smoking'].classes_)
    Family_Heart_Disease = st.selectbox('Family Heart Disease', label_encoders['Family Heart Disease'].classes_)
    Diabetes = st.selectbox('Diabetes', label_encoders['Diabetes'].classes_)
    BMI = st.number_input('BMI', value=25.0)
    High_Blood_Pressure = st.selectbox('High Blood Pressure', label_encoders['High Blood Pressure'].classes_)
    Low_HDL_Cholesterol = st.selectbox('Low HDL Cholesterol', label_encoders['Low HDL Cholesterol'].classes_)
    High_LDL_Cholesterol = st.selectbox('High LDL Cholesterol', label_encoders['High LDL Cholesterol'].classes_)
    Alcohol_Consumption = st.selectbox('Alcohol Consumption', label_encoders['Alcohol Consumption'].classes_)
    Stress_Level = st.selectbox('Stress Level', label_encoders['Stress Level'].classes_)
    Sleep_Hours = st.number_input('Sleep Hours', min_value=0.0, max_value=24.0, value=7.0)
    Sugar_Consumption = st.selectbox('Sugar Consumption', label_encoders['Sugar Consumption'].classes_)
    Triglyceride_Level = st.number_input('Triglyceride Level', value=150.0)
    Fasting_Blood_Sugar = st.number_input('Fasting Blood Sugar', value=100.0)
    CRP_Level = st.number_input('CRP Level', value=10.0)
    Homocysteine_Level = st.number_input('Homocysteine Level', value=8.0)

    submit = st.form_submit_button("Predict Heart Disease")

# Handle prediction
if submit:
    input_data = {
        'Age': Age,
        'Gender': Gender,
        'Blood Pressure': Blood_Pressure,
        'Cholesterol Level': Cholesterol_Level,
        'Exercise Habits': Exercise_Habits,
        'Smoking': Smoking,
        'Family Heart Disease': Family_Heart_Disease,
        'Diabetes': Diabetes,
        'BMI': BMI,
        'High Blood Pressure': High_Blood_Pressure,
        'Low HDL Cholesterol': Low_HDL_Cholesterol,
        'High LDL Cholesterol': High_LDL_Cholesterol,
        'Alcohol Consumption': Alcohol_Consumption,
        'Stress Level': Stress_Level,
        'Sleep Hours': Sleep_Hours,
        'Sugar Consumption': Sugar_Consumption,
        'Triglyceride Level': Triglyceride_Level,
        'Fasting Blood Sugar': Fasting_Blood_Sugar,
        'CRP Level': CRP_Level,
        'Homocysteine Level': Homocysteine_Level
    }

    input_df = pd.DataFrame(input_data, index=[0])

    # Encode categorical features
    for col in input_df.columns:
        if col in label_encoders:
            input_df[col] = label_encoders[col].transform(input_df[col])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error("⚠️ The person is likely to have heart disease.")
        st.image("https://cdn.pixabay.com/photo/2017/01/31/20/14/heart-2026421_1280.png", width=200)
    else:
        st.success("✅ The person is unlikely to have heart disease.")
        st.image("https://cdn.pixabay.com/photo/2020/04/08/14/25/heart-5016173_1280.png", width=200)

    st.subheader("Prediction Probability")
    st.write({
        'No Disease': str(round(probability[0]*100, 2)) + '%',
        'Yes Disease': str(round(probability[1]*100, 2)) + '%'
    })
