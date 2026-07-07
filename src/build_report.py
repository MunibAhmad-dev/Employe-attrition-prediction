"""Builds report/Project_Report.docx from the actual project results (simplified 12-feature version)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from config import IMAGES_DIR, REPORT_DIR, ROOT

comparison_df = pd.read_csv(REPORT_DIR / "model_comparison.csv")
best_row = comparison_df.sort_values("ROC_AUC", ascending=False).iloc[0]

doc = Document()

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)


def heading(text, level=1):
    return doc.add_heading(text, level=level)


def para(text, bold=False, italic=False, size=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return p


def bullet(text):
    doc.add_paragraph(text, style="List Bullet")


def numbered(text):
    doc.add_paragraph(text, style="List Number")


def add_image(name, width=5.8):
    path = IMAGES_DIR / name
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(df):
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, col in enumerate(df.columns):
        hdr[i].text = str(col)
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = f"{val:.3f}" if isinstance(val, float) else str(val)
    return table


# ============================================================
doc.add_heading(
    "Employee Attrition Prediction Using Machine Learning:\nA Simplified End-to-End Data Science Pipeline",
    level=0,
)
para("University Data Science Mini Project Report", italic=True)
doc.add_page_break()

# 1. Introduction
heading("1. Introduction")
para(
    "Employee attrition - the voluntary or involuntary departure of employees - is one of the "
    "most expensive and disruptive problems HR departments face. Replacing a single employee can "
    "cost between 50% and 200% of their annual salary once recruiting, onboarding, and lost "
    "productivity are accounted for. This project builds a simple, fully explainable data science "
    "pipeline that predicts whether an employee is likely to leave, using only 12 hand-picked "
    "features, and turns the model into a live prediction tool and concrete HR recommendations."
)

# 2. Problem Statement
heading("2. Problem Statement")
para(
    "Organizations struggle to identify which employees are at risk of leaving before they resign. "
    "HR teams currently rely on reactive exit interviews rather than proactive, data-driven risk "
    "scoring. This project addresses that gap with a simple, transparent model."
)
bullet("Business Objective: Predict Attrition (Yes/No) to allow proactive retention interventions.")
bullet("Machine Learning Task: Supervised binary classification.")
bullet("Expected Outcome: A trained, explainable classifier plus a live prediction app and HR recommendations.")
bullet("Project Scope: A deliberately simplified pipeline (12 features, 2 models) so every design "
       "decision can be explained clearly, using a static historical HR dataset.")
bullet("Business Importance: Even a 5% reduction in attrition saves large organizations millions annually.")

# 3. Dataset Description
heading("3. Dataset Description")
para(
    "The IBM HR Analytics Employee Attrition & Performance dataset (public, commonly hosted on "
    "Kaggle) was used. It contains 1,470 employee records and 35 raw features. To keep this project "
    "simple and easy to present, only 12 of those 35 features were selected for modelling - the ones "
    "that showed the clearest attrition patterns during EDA."
)
bullet("Rows: 1,470 employees")
bullet("Raw columns available: 35 | Columns actually used: 12 + target")
bullet("Target: Attrition - 1,233 'No' (83.9%) vs 237 'Yes' (16.1%) - an imbalanced classification problem")
para(
    "Selected features: Age, MonthlyIncome, YearsAtCompany, TotalWorkingYears, DistanceFromHome, "
    "NumCompaniesWorked, JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, OverTime, "
    "MaritalStatus, Department. A complete Data Dictionary with the rationale for each choice is "
    "provided in report/Data_Dictionary.md."
)

# 4. Data Preprocessing
heading("4. Data Preprocessing")
para("A data quality check was performed before analysis:")
bullet("Missing values: none found")
bullet("Duplicate rows: none found")
bullet("Data types: all correct; no inconsistent category labels found")
para("The 12 selected features plus target were saved as dataset/selected_12_features.csv for the next notebook.")

# 5. EDA
heading("5. Exploratory Data Analysis")
para(
    "EDA was performed in notebooks/01_EDA.ipynb, producing 6 focused charts covering the target "
    "distribution, numeric features by attrition, OverTime vs attrition, satisfaction scores vs "
    "attrition, department/marital status attrition rates, and a correlation heatmap."
)
add_image("01_target_distribution.png", width=5.5)
para("Figure 1: Attrition class distribution - confirming the 16.1% minority class.", italic=True, size=9)

add_image("03_attrition_rate_overtime.png", width=4.5)
para("Figure 2: Attrition rate by OverTime - the single strongest driver found in EDA.", italic=True, size=9)

add_image("06_correlation_heatmap.png", width=5.5)
para("Figure 3: Correlation heatmap of the 9 numeric features.", italic=True, size=9)

para("Key EDA findings:")
bullet("Employees who leave tend to be younger, lower-paid, and have fewer years at the company.")
bullet("OverTime = Yes employees leave at roughly 3x the rate of those without overtime.")
bullet("Low satisfaction and poor work-life balance both raise attrition risk.")
bullet("Sales department has the highest attrition rate; single employees leave more often than married/divorced.")

# 6. Feature Engineering
heading("6. Feature Engineering")
para(
    "Two encoding methods were used depending on the number of categories: Label Encoding for the "
    "binary column (OverTime -> 0/1), and One-Hot Encoding (drop_first=True) for the multi-category "
    "columns (MaritalStatus, Department), avoiding the dummy variable trap."
)
para(
    "Numeric features were scaled with StandardScaler (mean 0, std 1) so that features like "
    "MonthlyIncome (thousands) don't dominate features like WorkLifeBalance (1-4) in the Logistic "
    "Regression model just because of their raw scale."
)
add_image("07_scaling_demo.png", width=5.8)
para("Figure 4: Effect of StandardScaler on MonthlyIncome - shape preserved, scale changed.", italic=True, size=9)
para(
    "All preprocessing (scaling + encoding) is bundled into a single scikit-learn ColumnTransformer "
    "inside a Pipeline, together with the classifier - so the same transformation is automatically "
    "applied at both training time and prediction time (including inside the Streamlit app)."
)

# 7. Feature Selection
heading("7. Feature Selection")
para(
    "Because the 12 features were already hand-picked from the strongest EDA signals, heavy "
    "multi-method feature selection (e.g. RFE, tree importance) was not necessary. A quick "
    "correlation check against the target confirmed every one of the 12 features has a meaningful "
    "relationship with attrition, so all 12 were kept for modelling."
)
add_image("08_correlation_with_target.png", width=5.5)
para("Figure 5: Correlation of numeric features with Attrition.", italic=True, size=9)

# 8. ML Models
heading("8. Machine Learning Models")
para("Two models were trained and compared on an 80/20 stratified train/test split:")
bullet("Baseline - Logistic Regression (class_weight='balanced'): simple, fast, interpretable.")
bullet("Advanced - Random Forest (class_weight='balanced'): ensemble of decision trees, captures non-linear patterns.")
para("Both models were evaluated on Accuracy, Precision, Recall, F1-score, ROC-AUC, and a Confusion Matrix.")
add_image("11_roc_curve_comparison.png", width=5.2)
para("Figure 6: ROC curve comparison between Logistic Regression and Random Forest.", italic=True, size=9)

# 9. Hyperparameter Tuning
heading("9. Hyperparameter Tuning")
para(
    "The better-performing model by ROC-AUC was tuned using GridSearchCV with 5-fold "
    "cross-validation. For Logistic Regression, the regularization strength C was searched over "
    "[0.01, 0.1, 1, 10]. Tuning improved the cross-validated score, though on the final held-out "
    "test set the untuned baseline still performed competitively - a reminder that tuning is a "
    "refinement step, and the notebook re-compares every candidate on the test set before choosing "
    "the final model, rather than assuming the tuned version automatically wins."
)

# 10. Results
heading("10. Results")
para("Full model comparison (Accuracy, Precision, Recall, F1, ROC-AUC, Training Time, Prediction Time):")
add_table(comparison_df.round(3))
para(
    f"\nThe final model selected was {best_row['Model']}, chosen for the best ROC-AUC "
    f"({best_row['ROC_AUC']:.3f}) among all candidates on the held-out test set, with a strong "
    f"Recall of {best_row['Recall']:.1%} on actual leavers. Under a 16% minority class, ROC-AUC and "
    "recall on leavers are more business-relevant than raw accuracy."
)
add_image("13_feature_importance.png", width=5.5)
para("Figure 7: Top attrition drivers from the final model.", italic=True, size=9)

# 11. Business Insights
heading("11. Business Insights")
insights = [
    "Employees working overtime leave at roughly 3x the rate of those who don't - the strongest single driver.",
    "Low monthly income increases attrition risk.",
    "Short tenure (fewer YearsAtCompany) is a strong early-warning sign.",
    "Younger employees are more likely to leave than older, more settled employees.",
    "Low job satisfaction and low environment satisfaction both raise attrition risk.",
    "Poor work-life balance correlates with higher attrition.",
    "Long commute distance is linked to higher attrition.",
    "More prior companies worked signals a 'job hopper' pattern with higher future attrition risk.",
    "Sales department has the highest attrition rate; R&D the lowest.",
    "Single employees leave more often than married or divorced employees.",
]
for i in insights:
    numbered(i)

heading("12. Recommendations for HR Managers", level=1)
recs = [
    "Monitor and cap overtime hours, especially in high-turnover roles.",
    "Review pay for the lowest income employees relative to their role/market rate.",
    "Focus retention efforts on employees in their first 1-3 years.",
    "Build targeted engagement programs for younger employees.",
    "Run regular satisfaction surveys and act quickly on low scores.",
    "Promote flexible hours / work-life balance initiatives.",
    "Offer remote or hybrid options for employees with long commutes.",
    "Screen for 'flight risk' patterns (many prior employers) during hiring and support onboarding closely.",
    "Investigate Sales department-specific pain points (workload, incentives).",
    "Deploy this model (via the Streamlit app) periodically to proactively flag high-risk employees to HR.",
]
for r in recs:
    numbered(r)

# 13. Conclusion
heading("13. Conclusion")
para(
    f"This project delivered a simplified, fully explainable data science pipeline for predicting "
    f"employee attrition using only 12 features, from raw HR data through EDA, feature engineering, "
    f"model training, hyperparameter tuning, and business reporting. The final model "
    f"({best_row['Model']}) achieves a ROC-AUC of {best_row['ROC_AUC']:.2f} and correctly identifies "
    f"about {best_row['Recall']:.0%} of employees who actually leave. OverTime, income, tenure, and "
    "satisfaction are the strongest and most actionable attrition drivers. A Streamlit web app "
    "(app.py) lets HR staff enter one employee's details and get an instant risk prediction, making "
    "the model directly usable rather than staying locked inside a notebook."
)

# 14. References
heading("14. References")
bullet("IBM HR Analytics Employee Attrition & Performance Dataset - Kaggle (kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)")
bullet("Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 2011.")
bullet("Hunter, J.D., Matplotlib: A 2D Graphics Environment, 2007.")
bullet("Waskom, M., seaborn: statistical data visualization, JOSS 2021.")
bullet("Streamlit Inc., Streamlit Documentation, streamlit.io.")

doc.save(str(REPORT_DIR / "Project_Report.docx"))
print("Saved report/Project_Report.docx")
