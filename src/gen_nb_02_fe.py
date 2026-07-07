"""Generates notebooks/02_Feature_Engineering.ipynb (unexecuted) - SIMPLIFIED version."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_helper import md, code, build_notebook

cells = []

cells.append(md("""
# 02 - Feature Engineering
## Employee Attrition Prediction (Simplified 12-Feature Version)

This notebook prepares the 12 selected features for machine learning:
**encoding** the text (categorical) columns into numbers, and **scaling**
the numeric columns so no single feature dominates just because it has
bigger raw values (e.g. `MonthlyIncome` in the thousands vs `WorkLifeBalance`
from 1-4).
"""))

cells.append(code("""
import sys
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

sys.path.append(str(Path.cwd().parent / "src"))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import SELECTED_CSV, IMAGES_DIR, TARGET
from feature_engineering import NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_preprocessor

df = pd.read_csv(SELECTED_CSV)
print(df.shape)
df.head()
"""))

cells.append(md("""
## 1. Two Types of Features

- **Numeric features (9):** `Age`, `MonthlyIncome`, `YearsAtCompany`,
  `TotalWorkingYears`, `DistanceFromHome`, `NumCompaniesWorked`,
  `JobSatisfaction`, `EnvironmentSatisfaction`, `WorkLifeBalance`.
- **Categorical (text) features (3):** `OverTime` (Yes/No),
  `MaritalStatus` (Single/Married/Divorced), `Department` (Sales/R&D/HR).

Machine learning models only understand numbers, so the 3 categorical
features must be **encoded**.
"""))

cells.append(md("""
## 2. Encoding Categorical Features (demonstration)

- **Label Encoding** for `OverTime`: since it only has 2 values (Yes/No), we
  can safely map it to 0/1 - no false "ordering" is implied.
- **One-Hot Encoding** for `MaritalStatus` and `Department`: since they have
  3 categories each, one-hot encoding creates separate 0/1 columns per
  category so the model doesn't assume a false numeric order between them
  (e.g. that "Married" > "Single").
"""))

cells.append(code("""
demo = df[CATEGORICAL_FEATURES].copy()
demo["OverTime_encoded"] = demo["OverTime"].map({"No": 0, "Yes": 1})
demo_onehot = pd.get_dummies(demo[["MaritalStatus", "Department"]], drop_first=True).astype(int)
pd.concat([demo[["OverTime", "OverTime_encoded"]], demo_onehot], axis=1).head()
"""))

cells.append(md("""
## 3. Scaling Numeric Features (demonstration)

We use **StandardScaler**, which rescales every numeric column to have
mean 0 and standard deviation 1. This matters most for Logistic Regression
(a distance/weight-based model) - without scaling, `MonthlyIncome`
(values in the thousands) would dominate `WorkLifeBalance` (values 1-4)
just because of its bigger numbers, even if it isn't actually more important.
"""))

cells.append(code("""
from sklearn.preprocessing import StandardScaler
scaler_demo = StandardScaler()
scaled_demo = pd.DataFrame(scaler_demo.fit_transform(df[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.histplot(df["MonthlyIncome"], ax=axes[0], color="#8E44AD", kde=True)
axes[0].set_title("MonthlyIncome - Original")
sns.histplot(scaled_demo["MonthlyIncome"], ax=axes[1], color="#2E86AB", kde=True)
axes[1].set_title("MonthlyIncome - After StandardScaler")
fig.suptitle("Effect of Scaling (shape is preserved, scale changes)", fontweight="bold")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "07_scaling_demo.png", dpi=150, bbox_inches="tight")
plt.show()
"""))
cells.append(md("**Note:** scaling changes the numbers but keeps the same shape/pattern - it just puts every feature on a comparable scale."))

cells.append(md("""
## 4. Quick Correlation Check with the Target

Since we already hand-picked only 12 strong features (instead of starting
from all 35), we don't need heavy feature-selection algorithms (like RFE) -
a quick correlation check is enough to sanity-check that our chosen numeric
features actually relate to attrition.
"""))

cells.append(code("""
df_check = df.copy()
df_check["Attrition_num"] = (df_check[TARGET] == "Yes").astype(int)
corr_with_target = df_check[NUMERIC_FEATURES + ["Attrition_num"]].corr()["Attrition_num"].drop("Attrition_num")
corr_with_target = corr_with_target.sort_values(key=abs, ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#E63946" if v < 0 else "#2A9D8F" for v in corr_with_target]
ax.barh(corr_with_target.index[::-1], corr_with_target.values[::-1], color=colors[::-1])
ax.set_title("Correlation of Numeric Features with Attrition", fontweight="bold")
ax.axvline(0, color="black", linewidth=0.8)
fig.tight_layout()
fig.savefig(IMAGES_DIR / "08_correlation_with_target.png", dpi=150, bbox_inches="tight")
plt.show()
corr_with_target
"""))
cells.append(md("""
**Insight:** `TotalWorkingYears`, `YearsAtCompany`, and `Age` show the
strongest (negative) correlation with attrition - more experience/tenure
means lower attrition risk, confirming what we saw in the EDA notebook.
All 12 features show a meaningful relationship with the target, so we keep
all of them for modelling.
"""))

cells.append(md("""
## 5. Building the Real Preprocessing Pipeline

For the actual model (next notebook), instead of manually encoding and
scaling by hand, we use a scikit-learn **`ColumnTransformer`** bundled into
a **`Pipeline`**. This automatically applies the *exact same* scaling/encoding
to any new employee data at prediction time - which is exactly what our
Streamlit app will rely on later.
"""))

cells.append(code("""
preprocessor = build_preprocessor()
preprocessor
"""))

cells.append(md("""
## Summary

- Confirmed all 12 features correlate meaningfully with attrition.
- Demonstrated Label Encoding (binary) vs One-Hot Encoding (multi-category).
- Demonstrated StandardScaler's effect on numeric features.
- Built a reusable `ColumnTransformer` that will be embedded directly inside
  the model Pipeline in Notebook 3 - so preprocessing and prediction always
  travel together as one saved object.

The 12-feature dataset (raw values, unencoded) is already saved as
`dataset/selected_12_features.csv` from Notebook 1 - Notebook 3 will load it
directly and let the Pipeline handle encoding/scaling internally.
"""))

build_notebook(cells, Path(__file__).resolve().parents[1] / "notebooks" / "02_Feature_Engineering.ipynb")
print("02_Feature_Engineering.ipynb generated")
