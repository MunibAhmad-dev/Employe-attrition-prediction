"""Generates notebooks/01_EDA.ipynb (unexecuted) - SIMPLIFIED, 12-feature version."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_helper import md, code, build_notebook
from feature_engineering import FEATURE_RATIONALE

cells = []

cells.append(md("""
# 01 - Exploratory Data Analysis
## Employee Attrition Prediction Using Machine Learning (Simplified 12-Feature Version)

This project predicts whether an employee will leave the company
(`Attrition`: Yes/No). To keep the project simple and easy to explain, we use
only **12 hand-picked features** out of the 35 available in the raw dataset,
chosen because they showed the clearest attrition patterns.

**Problem Statement:** HR teams find out why an employee left only after they
resign. This project predicts attrition risk in advance so HR can act early.

**Machine Learning Task:** Supervised binary classification.

**Business Objective:** Flag high-risk employees early and give HR concrete,
data-driven retention actions.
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

from config import RAW_CSV, SELECTED_CSV, IMAGES_DIR, TARGET
from feature_engineering import SELECTED_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, FEATURE_RATIONALE

sns.set_theme(style="whitegrid", palette="Set2")
PALETTE = ["#2E86AB", "#E63946", "#2A9D8F", "#F4A261"]
pd.set_option("display.max_columns", 40)
"""))

cells.append(md("""
## 1. Data Collection

**Source:** IBM HR Analytics Employee Attrition dataset (public, Kaggle-hosted).
1,470 employee records, 35 raw columns, binary target `Attrition`.
"""))

cells.append(code("""
df_raw = pd.read_csv(RAW_CSV)
print("Raw shape:", df_raw.shape)
df_raw.head()
"""))

cells.append(md("""
## 2. Selecting the 12 Features

Instead of using all 35 columns, we keep only the features that showed the
strongest, most explainable relationship with attrition. This keeps the
model simple, fast, and easy to present.

| Feature | Why it was kept |
|---|---|
""" + "\n".join(f"| {k} | {v} |" for k, v in FEATURE_RATIONALE.items())))

cells.append(code("""
df = df_raw[SELECTED_FEATURES + [TARGET]].copy()
print("Selected shape:", df.shape)
df.head()
"""))

cells.append(md("## 3. Quick Data Quality Check"))
cells.append(code("""
print("Missing values:\\n", df.isnull().sum())
print("\\nDuplicate rows:", df.duplicated().sum())
print("\\nData types:\\n", df.dtypes)
"""))
cells.append(md("**Finding:** no missing values, no duplicates, and every column has the correct data type - the data is clean and ready to analyze."))

cells.append(code("""
df.describe()
"""))

cells.append(md("## 4. Exploratory Data Analysis"))
cells.append(md("### 4.1 Target Distribution"))
cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
counts = df[TARGET].value_counts()
sns.countplot(x=TARGET, data=df, hue=TARGET, palette=PALETTE, legend=False, ax=axes[0])
axes[0].set_title("Attrition Count")
axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%", colors=PALETTE, startangle=90)
axes[1].set_title("Attrition Proportion")
fig.suptitle("Target Variable Distribution", fontweight="bold")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "01_target_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Attrition rate: {(df[TARGET]=='Yes').mean()*100:.1f}%")
"""))
cells.append(md("**Insight:** only ~16% of employees left - this is an imbalanced dataset, so we'll judge models on Precision/Recall/F1/ROC-AUC, not just accuracy."))

cells.append(md("### 4.2 Numeric Features by Attrition (Boxplots)"))
cells.append(code("""
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
box_features = ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "NumCompaniesWorked"]
for ax, col in zip(axes, box_features):
    sns.boxplot(x=TARGET, y=col, data=df, hue=TARGET, palette=PALETTE, legend=False, ax=ax)
    ax.set_title(col)
fig.suptitle("Numeric Features by Attrition", fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(IMAGES_DIR / "02_boxplots_by_attrition.png", dpi=150, bbox_inches="tight")
plt.show()
"""))
cells.append(md("**Insight:** employees who leave tend to be younger, lower-paid, and have fewer years at the company - a classic early-tenure flight-risk pattern."))

cells.append(md("### 4.3 OverTime vs Attrition"))
cells.append(code("""
rate = df.groupby("OverTime")[TARGET].apply(lambda s: (s == "Yes").mean() * 100)
fig, ax = plt.subplots(figsize=(6, 4.5))
rate.plot(kind="bar", ax=ax, color=[PALETTE[0], PALETTE[1]])
ax.set_title("Attrition Rate (%) by OverTime", fontweight="bold")
ax.set_ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
fig.tight_layout()
fig.savefig(IMAGES_DIR / "03_attrition_rate_overtime.png", dpi=150, bbox_inches="tight")
plt.show()
print(rate.round(1))
"""))
cells.append(md("**Insight:** employees working overtime leave at roughly 3x the rate of those who don't - the single strongest signal in the dataset."))

cells.append(md("### 4.4 Satisfaction & Work-Life Balance vs Attrition"))
cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col in zip(axes, ["JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"]):
    sns.countplot(x=col, hue=TARGET, data=df, palette=PALETTE, ax=ax)
    ax.set_title(f"{col} vs Attrition")
fig.suptitle("Satisfaction Scores vs Attrition (1=Low ... 4=Very High / Best)", fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(IMAGES_DIR / "04_satisfaction_vs_attrition.png", dpi=150, bbox_inches="tight")
plt.show()
"""))
cells.append(md("**Insight:** low satisfaction and poor work-life balance scores (1) show a noticeably higher share of attrition than high scores (4)."))

cells.append(md("### 4.5 Department & Marital Status vs Attrition"))
cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col in zip(axes, ["Department", "MaritalStatus"]):
    rate = df.groupby(col)[TARGET].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
    rate.plot(kind="bar", ax=ax, color=PALETTE[2])
    ax.set_title(f"Attrition Rate (%) by {col}")
    ax.set_ylabel("Attrition Rate (%)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "05_department_maritalstatus_attrition.png", dpi=150, bbox_inches="tight")
plt.show()
"""))
cells.append(md("**Insight:** Sales has the highest departmental attrition rate; single employees leave more often than married/divorced employees."))

cells.append(md("### 4.6 Correlation Heatmap (Numeric Features)"))
cells.append(code("""
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[NUMERIC_FEATURES].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Between Numeric Features", fontweight="bold")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
"""))
cells.append(md("**Insight:** `TotalWorkingYears` and `YearsAtCompany` are moderately correlated (career length vs company tenure) - expected and not a concern for the models we'll use."))

cells.append(md("""
## 5. Summary of EDA Findings

1. Attrition is imbalanced (~16%) -> use Precision/Recall/F1/ROC-AUC, not just accuracy.
2. OverTime is the strongest single driver (~3x higher attrition).
3. Younger, lower-paid, shorter-tenure employees are more likely to leave.
4. Low satisfaction / poor work-life balance increases attrition.
5. Sales department and single employees show higher attrition.

The 12-feature dataset is saved below for the next notebook.
"""))
cells.append(code("""
df.to_csv(SELECTED_CSV, index=False)
print("Saved:", SELECTED_CSV, df.shape)
"""))

build_notebook(cells, Path(__file__).resolve().parents[1] / "notebooks" / "01_EDA.ipynb")
print("01_EDA.ipynb generated")
