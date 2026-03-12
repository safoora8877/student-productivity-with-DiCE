# app.py

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import dice_ml
from dice_ml import Dice

# ---------------------------------
# Load Trained Model
# ---------------------------------
@st.cache_resource
def load_model():
    with open("final_model.sav", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# ---------------------------------
# Load Dataset (For DiCE)
# ---------------------------------
@st.cache_resource
def load_data():
    df = pd.read_csv("student_productivity_distraction_dataset_20000.csv")
    df = df.drop(["student_id","gender"], axis=1)  
    return df

df = load_data()

# ---------------------------------
# App UI
# ---------------------------------
st.title("Student Productivity Prediction 🌿")
st.write("Predict productivity and get improvement suggestions if your productivity is below 65.")

# ---------------------------------
# Inputs
# ---------------------------------
age = st.number_input("Age", 10, 100, 20)
study_hours_per_day = st.slider("Study Hours per Day", 0.0, 24.0, 5.0)
sleep_hours = st.slider("Sleep Hours", 0.0, 24.0, 7.0)
phone_usage_hours = st.slider("Phone Usage Hours", 0.0, 24.0, 3.0)
social_media_hours = st.slider("Social Media Hours", 0.0, 24.0, 2.0)
youtube_hours = st.slider("YouTube Hours", 0.0, 24.0, 1.0)
gaming_hours = st.slider("Gaming Hours", 0.0, 24.0, 1.5)

# -----------------------------
# Validation: sum of hours <= 24
# -----------------------------
total_hours = study_hours_per_day + sleep_hours + phone_usage_hours + social_media_hours + youtube_hours + gaming_hours

if total_hours > 24:
    st.error(f"❌ The total hours per day cannot exceed 24! Currently: {total_hours} hours.")
    st.stop()  # Stop execution here, disable submission


breaks_per_day = st.number_input("Breaks Per Day", 0, 20, 3)
coffee_intake_mg = st.number_input("Coffee Intake (mg)", 0, 1000, 150)
exercise_minutes = st.number_input("Exercise Minutes", 0, 500, 30)
assignments_completed = st.number_input("Assignments Completed", 0, 100, 4)
attendance_percentage = st.number_input("Attendance (%)", 0.0, 100.0, 90.0)
stress_level = st.number_input("Stress Level (1-10)", 1, 10, 3)
focus_score = st.number_input("Focus Score (0-100)", 0, 100, 80)
final_grade = st.number_input("Final Grade (0-100)", 0.0, 100.0, 85.0)

# ---------------------------------
# Prediction
# ---------------------------------
if st.button("Predict Productivity"):

    input_data = np.array([[
        age, study_hours_per_day, sleep_hours, phone_usage_hours,
        social_media_hours, youtube_hours, gaming_hours,
        breaks_per_day, coffee_intake_mg, exercise_minutes,
        assignments_completed, attendance_percentage,
        stress_level, focus_score, final_grade
    ]])

    prediction = model.predict(input_data)[0]

    st.success(f"🎯 Predicted Productivity Score: {prediction:.2f}")

    
    # ---------------------------------
    # DIce Counterfactuals
    # ---------------------------------
    if prediction < 65:

        st.subheader("🌟 3 Ways to Improve Productivity")

        continuous_features = [
            'age','study_hours_per_day','sleep_hours',
            'phone_usage_hours','social_media_hours',
            'youtube_hours','gaming_hours','breaks_per_day',
            'coffee_intake_mg','exercise_minutes',
            'assignments_completed','attendance_percentage',
            'stress_level','focus_score','final_grade'
        ]

        # Create DiCE Data Object
        data = dice_ml.Data(
            dataframe=df,
            continuous_features=continuous_features,
            outcome_name='productivity_score'
        )

        # Create DiCE Model Object
        m = dice_ml.Model(
            model=model,
            backend='sklearn',
            model_type='regressor'
        )

        my_dice = Dice(data, m, method="genetic")

        # Create Query Instance
        query_instance = pd.DataFrame([[
            age, study_hours_per_day, sleep_hours, phone_usage_hours,
            social_media_hours, youtube_hours, gaming_hours,
            breaks_per_day, coffee_intake_mg, exercise_minutes,
            assignments_completed, attendance_percentage,
            stress_level, focus_score, final_grade
        ]], columns=continuous_features)
    

        features_to_vary = [
    'study_hours_per_day',
    'sleep_hours',
    'phone_usage_hours',
    'social_media_hours',
    'youtube_hours',
    'gaming_hours',
    'breaks_per_day',
    'exercise_minutes',
    'attendance_percentage',
    'stress_level',
    'focus_score'
]
        
        permitted_range = {
    'study_hours_per_day': [0, 10],
    'sleep_hours': [4, 9],
    'phone_usage_hours': [0, 6],
    'social_media_hours': [0, 6],
    'youtube_hours': [0, 6],
    'gaming_hours': [0, 6],
    'breaks_per_day': [0, 15],
    'exercise_minutes': [0, 180],
    'attendance_percentage': [0, 100],
    'stress_level': [0, 10],
    'focus_score': [0, 100]
}

        # Generate Counterfactuals
        dice_exp = my_dice.generate_counterfactuals(
            query_instance,
            total_CFs=3,
            desired_range=[65, 100],
            features_to_vary=features_to_vary,
            permitted_range=permitted_range

        )

        cf_df = dice_exp.cf_examples_list[0].final_cfs_df

        for i in range(len(cf_df)):
            st.markdown(f"### 🔹 Improvement Plan {i+1}")
            
            # Show counterfactual
            st.dataframe(cf_df.iloc[[i]])

            # 🔥 Keep only training features
            input_df = cf_df.iloc[[i]].copy()

            # Remove target if it exists
            input_df = input_df.drop(columns=["productivity_score"], errors="ignore")

            # Ensure exact same feature order as training
            input_df = input_df[model.feature_names_in_]

            # Predict
            new_score = model.predict(input_df)[0]

            st.write(f"📈 Predicted Score After Changes: {new_score:.2f}")

        
    else:
        st.info("Your productivity score is good! Keep up the great work! 🌟")

  # ---------------------------------
    # SHAP Explanation
    # ---------------------------------
    st.subheader("Feature Explanation (SHAP)")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()
    shap.bar_plot(shap_values[0], show=False)
    st.pyplot(fig)

# -------------------------------
    # User-friendly SHAP explanation
    # -------------------------------
    st.subheader("Understanding the SHAP Graph 🌟")
    st.info("""
    - **Red bars = helping** → This factor is increasing productivity for this student.
    - **Blue bars = hurting** → This factor is decreasing productivity for this student.
    - Blue doesn’t mean the factor is bad in general; red doesn’t mean it’s always good.
    - Example: You studied 4 hours but the bar is blue → it’s because the average student studies more hours, so this value is pulling the score down.
    - Essentially, the graph compares this student's value to the average student to show what is pushing the score up or down.
    """)

