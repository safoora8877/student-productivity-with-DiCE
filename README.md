# 🌿 Student Productivity Prediction App

This is a machine learning web application that predicts a student's productivity score based on inputs such as study hours, sleep duration, phone usage, social media time, stress level, focus, attendance, and other daily habits.

The app uses **XGBoost regression** for accurate predictions and **SHAP** for feature contribution explanations. It also integrates **DiCE (counterfactual explanations)** to provide actionable recommendations by generating alternative feature values that can improve productivity to a desired range (65–100).

---

## ✨ Features

- Predict student productivity score in real-time
- Input multiple lifestyle and academic features
- **SHAP-based explanations** to show feature importance
- **DiCE-based counterfactual explanations** to suggest 3 possible feature improvement strategies
- User-friendly **Streamlit interface**
- Interactive and interpretable AI-powered insights

---

## 🛠 Technologies Used

- Python
- XGBoost
- SHAP
- DiCE
- Pandas & NumPy
- Streamlit
- Scikit-learn

---

## 🎯 Goal of the Project

To build an explainable AI system that not only predicts student productivity but also provides transparent and actionable recommendations to help students improve their performance.

---

## 🚀 How It Works

1. User enters daily habit details.
2. The trained XGBoost model predicts the productivity score.
3. SHAP explains which features influenced the prediction.
4. If the score is below the desired threshold, DiCE generates 3 possible improvement strategies to reach the target range (65–100).

---
