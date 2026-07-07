"""Simplified feature set + preprocessing pipeline builder.

Only 12 hand-picked, easy-to-explain features are used (instead of all 35
raw columns). They were chosen because they showed the clearest attrition
patterns during EDA: overtime, pay, satisfaction, tenure, distance, and
personal/department context.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_FEATURES = [
    "Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears",
    "DistanceFromHome", "NumCompaniesWorked",
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
]

CATEGORICAL_FEATURES = ["OverTime", "MaritalStatus", "Department"]

SELECTED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_RATIONALE = {
    "Age": "Younger employees explore job options more; a well-known attrition signal.",
    "MonthlyIncome": "Low pay was the clearest financial driver of attrition found in EDA.",
    "YearsAtCompany": "Employees in their first few years are the highest flight-risk group.",
    "TotalWorkingYears": "Total career experience separates early-career risk from veteran stability.",
    "DistanceFromHome": "Long commutes were linked to higher attrition in the EDA charts.",
    "NumCompaniesWorked": "Employees who have already switched jobs often are more likely to switch again.",
    "JobSatisfaction": "Directly measures how happy the employee is with their job.",
    "EnvironmentSatisfaction": "Measures satisfaction with the physical/team work environment.",
    "WorkLifeBalance": "Poor balance was associated with higher attrition.",
    "OverTime": "The single strongest attrition driver found in EDA (~3x higher attrition rate).",
    "MaritalStatus": "Single employees showed higher attrition than married/divorced employees.",
    "Department": "Sales showed the highest departmental attrition rate; R&D the lowest.",
}


def build_preprocessor():
    """A ColumnTransformer that scales numeric features and one-hot encodes categorical ones.

    Bundling preprocessing into a scikit-learn Pipeline (see build_pipeline) means the exact
    same transformation is automatically applied at both training time and prediction time -
    no need to manually re-encode new employee data in the app.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def build_pipeline(classifier):
    """Combine preprocessing + a classifier into a single, saveable Pipeline object."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier),
    ])
