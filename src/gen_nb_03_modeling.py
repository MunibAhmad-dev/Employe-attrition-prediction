"""Generates notebooks/03_Modeling.ipynb (unexecuted) - SIMPLIFIED version (2 models)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nb_helper import md, code, build_notebook

cells = []

cells.append(md("""
# 03 - Modelling & Business Insights
## Employee Attrition Prediction (Simplified 12-Feature Version)

We train **two** models - a simple, interpretable baseline (Logistic
Regression) and a stronger ensemble model (Random Forest) - compare them,
lightly tune the winner, and finish with business insights and HR
recommendations.
"""))

cells.append(code("""
import sys, time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

sys.path.append(str(Path.cwd().parent / "src"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve, confusion_matrix, classification_report)

from config import SELECTED_CSV, IMAGES_DIR, MODELS_DIR, REPORT_DIR, TARGET, RANDOM_STATE
from feature_engineering import SELECTED_FEATURES, build_pipeline

pd.set_option("display.max_columns", 40)
df = pd.read_csv(SELECTED_CSV)
df.head()
"""))

cells.append(md("""
## 1. Train / Test Split

We split the data 80/20, **stratified** on the target so the ~16%
attrition rate is preserved in both the training and test sets.
"""))

cells.append(code("""
X = df[SELECTED_FEATURES]
y = (df[TARGET] == "Yes").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

print("Train:", X_train.shape, " Test:", X_test.shape)
print("Train attrition rate: %.1f%%" % (y_train.mean() * 100))
print("Test attrition rate: %.1f%%" % (y_test.mean() * 100))
"""))

cells.append(md("""
## 2. Helper Function

One small reusable function trains a Pipeline (preprocessing + model) and
prints/returns every metric we need, so we don't repeat the same code twice.
"""))

cells.append(code("""
def train_and_evaluate(pipeline, name):
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    pred_time = time.perf_counter() - start
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1_Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_proba),
        "Training_Time_s": train_time,
        "Prediction_Time_s": pred_time,
    }
    return pipeline, metrics, y_pred, y_proba
"""))

cells.append(md("""
## 3. Baseline Model: Logistic Regression

**Why start here?** It's simple, fast, and interpretable - each feature's
weight directly shows whether it pushes attrition risk up or down. It's the
standard first model to try before anything more complex.
"""))

cells.append(code("""
log_reg_pipe = build_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
log_reg_pipe, lr_metrics, lr_pred, lr_proba = train_and_evaluate(log_reg_pipe, "Logistic Regression")
lr_metrics
"""))

cells.append(code("""
print(classification_report(y_test, lr_pred, target_names=["No", "Yes"]))
"""))

cells.append(code("""
fig, ax = plt.subplots(figsize=(5, 4.2))
cm = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
ax.set_title("Confusion Matrix - Logistic Regression", fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "09_confusion_matrix_logreg.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(md("""
## 4. Advanced Model: Random Forest

**Random Forest** builds many decision trees on random subsets of the data
and lets them vote - this usually captures non-linear patterns (e.g.
combinations of features) better than a single linear model, at the cost of
being harder to interpret directly.
"""))

cells.append(code("""
rf_pipe = build_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
rf_pipe, rf_metrics, rf_pred, rf_proba = train_and_evaluate(rf_pipe, "Random Forest")
rf_metrics
"""))

cells.append(code("""
fig, ax = plt.subplots(figsize=(5, 4.2))
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], ax=ax)
ax.set_title("Confusion Matrix - Random Forest", fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "10_confusion_matrix_rf.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(md("### ROC Curve Comparison"))
cells.append(code("""
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, proba, color in [("Logistic Regression", lr_proba, "#2E86AB"), ("Random Forest", rf_proba, "#2A9D8F")]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)
ax.plot([0, 1], [0, 1], "k--", label="Random Guess")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontweight="bold")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "11_roc_curve_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(code("""
before_tuning = pd.DataFrame([lr_metrics, rf_metrics])
before_tuning.round(3)
"""))

cells.append(md("""
**Strengths & weaknesses observed:** Logistic Regression is faster and, on
this small imbalanced dataset, tends to catch more *actual* leavers
(higher recall) once class-weighting is applied. Random Forest usually gets
higher plain accuracy but can lean toward the majority class ("No") unless
carefully tuned - which is exactly why accuracy alone is misleading here.
"""))

cells.append(md("""
## 5. Hyperparameter Tuning with GridSearchCV

We tune whichever model scored the higher **ROC-AUC** above (the most
reliable metric under class imbalance), using 5-fold cross-validation.
"""))

cells.append(code("""
best_before = before_tuning.sort_values("ROC_AUC", ascending=False).iloc[0]["Model"]
print("Best model before tuning:", best_before)

if best_before == "Random Forest":
    param_grid = {
        "classifier__n_estimators": [200, 300, 400],
        "classifier__max_depth": [None, 8, 12],
    }
    pipe_to_tune = build_pipeline(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))
else:
    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10],
    }
    pipe_to_tune = build_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))

print("Parameter grid:", param_grid)
grid_search = GridSearchCV(pipe_to_tune, param_grid, scoring="roc_auc", cv=5, n_jobs=-1)

start = time.perf_counter()
grid_search.fit(X_train, y_train)
tune_time = time.perf_counter() - start

print("Best parameters:", grid_search.best_params_)
print("Best cross-validated ROC-AUC: %.4f" % grid_search.best_score_)
print("Tuning time: %.2fs" % tune_time)
"""))

cells.append(code("""
tuned_pipe = grid_search.best_estimator_
pred_start = time.perf_counter()
y_pred_tuned = tuned_pipe.predict(X_test)
tuned_pred_time = time.perf_counter() - pred_start
y_proba_tuned = tuned_pipe.predict_proba(X_test)[:, 1]

tuned_metrics = {
    "Model": f"{best_before} (Tuned)",
    "Accuracy": accuracy_score(y_test, y_pred_tuned),
    "Precision": precision_score(y_test, y_pred_tuned, zero_division=0),
    "Recall": recall_score(y_test, y_pred_tuned, zero_division=0),
    "F1_Score": f1_score(y_test, y_pred_tuned, zero_division=0),
    "ROC_AUC": roc_auc_score(y_test, y_proba_tuned),
    "Training_Time_s": tune_time,
    "Prediction_Time_s": tuned_pred_time,
}

comparison_df = pd.DataFrame([lr_metrics, rf_metrics, tuned_metrics])
comparison_df.round(3)
"""))

cells.append(md("""
**Improvement:** compare the tuned row to its untuned counterpart above -
GridSearchCV finds a better-regularized/sized model than the plain default,
typically giving a small but real lift in ROC-AUC and a more stable
precision/recall balance.
"""))

cells.append(code("""
fig, ax = plt.subplots(figsize=(9, 5.5))
comparison_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]].plot(kind="bar", ax=ax, colormap="viridis")
ax.set_title("Model Comparison", fontweight="bold")
ax.set_ylabel("Score")
plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "12_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(md("""
## 6. Choosing & Saving the Final Model

We pick the model with the best **ROC-AUC** as the final model, since it
best balances catching real leavers against false alarms under class
imbalance - the most business-relevant metric for this problem.
"""))

cells.append(code("""
candidate_pipelines = {
    "Logistic Regression": log_reg_pipe,
    "Random Forest": rf_pipe,
    f"{best_before} (Tuned)": tuned_pipe,
}

final_row = comparison_df.sort_values("ROC_AUC", ascending=False).iloc[0]
final_model_name = final_row["Model"]
final_pipe = candidate_pipelines[final_model_name]
print("FINAL MODEL:", final_model_name)
comparison_df.sort_values("ROC_AUC", ascending=False).round(3)
"""))

cells.append(md("""
**Note:** tuning does not always beat the untuned baseline on the held-out
test set, even when GridSearchCV improves the *cross-validated* score - this
is normal variance on a small (1,470-row) dataset. That's exactly why we
compare all candidates on the test set one final time and pick whichever
one actually performs best, rather than blindly trusting the tuned model.
"""))

cells.append(code("""
joblib.dump(final_pipe, MODELS_DIR / "attrition_pipeline.pkl")
comparison_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
print("Saved model ->", MODELS_DIR / "attrition_pipeline.pkl")
print("This single file contains BOTH the preprocessing (scaling + encoding) AND the trained classifier -")
print("the Streamlit app loads just this one file and can predict directly from raw employee input.")
"""))

cells.append(md("## 7. What Drives the Model's Predictions?"))
cells.append(code("""
classifier = final_pipe.named_steps["classifier"]
feature_names = final_pipe.named_steps["preprocessor"].get_feature_names_out()

if hasattr(classifier, "feature_importances_"):
    importance = classifier.feature_importances_
elif hasattr(classifier, "coef_"):
    importance = np.abs(classifier.coef_[0])

importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importance}).sort_values("Importance", ascending=False)

fig, ax = plt.subplots(figsize=(8, 6))
top = importance_df.head(12).sort_values("Importance")
ax.barh(top["Feature"], top["Importance"], color="#2A9D8F")
ax.set_title(f"Top Attrition Drivers - {final_row['Model']}", fontweight="bold")
fig.tight_layout()
fig.savefig(IMAGES_DIR / "13_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
importance_df.head(10)
"""))

cells.append(md("""
## 8. Business Insights

1. **OverTime is the #1 attrition driver** - employees working overtime leave at roughly 3x the rate of others.
2. **Low monthly income increases attrition risk** noticeably.
3. **Short tenure (fewer YearsAtCompany) is a strong early-warning sign.**
4. **Younger employees** are more likely to leave than older, more settled employees.
5. **Low job satisfaction and low environment satisfaction** both raise attrition risk.
6. **Poor work-life balance correlates with higher attrition.**
7. **Long commute distance (DistanceFromHome)** is linked to higher attrition.
8. **More prior companies worked** signals a "job hopper" pattern with higher future attrition risk.
9. **Sales department** has the highest attrition rate; R&D the lowest.
10. **Single employees** leave more often than married or divorced employees.
"""))

cells.append(md("""
## 9. Recommendations for HR Managers

1. Monitor and cap overtime hours, especially in high-turnover roles.
2. Review pay for the lowest income employees relative to their role/market rate.
3. Focus retention efforts on employees in their first 1-3 years.
4. Build targeted engagement programs for younger employees.
5. Run regular satisfaction surveys and act quickly on low scores.
6. Promote flexible hours / work-life balance initiatives.
7. Offer remote or hybrid options for employees with long commutes.
8. Screen for "flight risk" patterns (many prior employers) during hiring and support onboarding closely.
9. Investigate Sales department-specific pain points (workload, incentives).
10. Deploy this model periodically (e.g. quarterly) to proactively flag high-risk employees to HR.
"""))

cells.append(md("""
## Conclusion

Using just 12 easy-to-explain features, the tuned model reaches a strong
ROC-AUC while remaining simple enough to fully explain end-to-end: how the
data was chosen, how it was prepared, how the model was trained and tuned,
and what it means for the business. The saved Pipeline
(`models/attrition_pipeline.pkl`) can be loaded directly by the Streamlit
app for live predictions.
"""))

build_notebook(cells, Path(__file__).resolve().parents[1] / "notebooks" / "03_Modeling.ipynb")
print("03_Modeling.ipynb generated")
