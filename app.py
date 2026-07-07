"""
Employee Attrition Prediction - Streamlit App

A simple web UI: enter one employee's details, click Predict, and see
whether the model thinks they are likely to leave (Attrition = Yes/No),
along with the predicted probability.

Run with:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "attrition_pipeline.pkl"

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊", layout="centered")

st.title("📊 Employee Attrition Predictor")
st.write(
    "Enter an employee's details below and click **Predict** to estimate the "
    "risk that they will leave the company. This app loads the exact model "
    "trained in `notebooks/03_Modeling.ipynb`."
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.divider()
st.subheader("Employee Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 30)
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
    years_at_company = st.slider("Years At Company", 0, 40, 3)
    total_working_years = st.slider("Total Working Years (career)", 0, 40, 5)
    distance_from_home = st.slider("Distance From Home (km)", 1, 30, 5)
    num_companies_worked = st.slider("Number of Companies Worked Previously", 0, 9, 1)

with col2:
    job_satisfaction = st.select_slider("Job Satisfaction", options=[1, 2, 3, 4], value=3,
                                         format_func=lambda x: {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}[x])
    environment_satisfaction = st.select_slider("Environment Satisfaction", options=[1, 2, 3, 4], value=3,
                                                 format_func=lambda x: {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}[x])
    work_life_balance = st.select_slider("Work-Life Balance", options=[1, 2, 3, 4], value=3,
                                          format_func=lambda x: {1: "1 - Bad", 2: "2 - Good", 3: "3 - Better", 4: "4 - Best"}[x])
    overtime = st.radio("Works Overtime?", ["No", "Yes"], horizontal=True)
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])

st.divider()

if st.button("🔍 Predict Attrition Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "Age": age,
        "MonthlyIncome": monthly_income,
        "YearsAtCompany": years_at_company,
        "TotalWorkingYears": total_working_years,
        "DistanceFromHome": distance_from_home,
        "NumCompaniesWorked": num_companies_worked,
        "JobSatisfaction": job_satisfaction,
        "EnvironmentSatisfaction": environment_satisfaction,
        "WorkLifeBalance": work_life_balance,
        "OverTime": overtime,
        "MaritalStatus": marital_status,
        "Department": department,
    }])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ **High Attrition Risk** — predicted probability of leaving: **{probability:.1%}**")
    else:
        st.success(f"✅ **Low Attrition Risk** — predicted probability of leaving: **{probability:.1%}**")

    st.progress(min(probability, 1.0))
    st.caption(
        "This is a statistical estimate based on patterns in historical HR data, "
        "not a certainty about any individual employee."
    )

st.divider()
st.caption(
    "Model: Logistic Regression (class-balanced) trained on 12 selected HR features. "
    "See `report/Project_Report.docx` and `notebooks/` for the full analysis."
)
