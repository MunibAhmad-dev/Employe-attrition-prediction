"""Builds presentation/Employee_Attrition_Presentation.pptx with speaker notes (simplified version)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

from config import IMAGES_DIR, REPORT_DIR, PRESENTATION_DIR

comparison_df = pd.read_csv(REPORT_DIR / "model_comparison.csv")
best_row = comparison_df.sort_values("ROC_AUC", ascending=False).iloc[0]

PRES_DIR = PRESENTATION_DIR

NAVY = RGBColor(0x1B, 0x2A, 0x41)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(blank_layout)


def set_background(slide, color=WHITE):
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = color


def add_title(slide, text, size=36, color=NAVY, top=0.4, height=1.1):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(top), Inches(12.1), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = True
    p.font.color.rgb = color


def add_bullets(slide, items, left=0.8, top=1.7, width=11.7, height=5.2, size=20, color=RGBColor(0x22, 0x22, 0x22)):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(10)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_pic(slide, name, left, top, width=None, height=None):
    path = IMAGES_DIR / name
    if path.exists():
        kwargs = {}
        if width:
            kwargs["width"] = Inches(width)
        if height:
            kwargs["height"] = Inches(height)
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kwargs)


def add_footer(slide, text="Employee Attrition Prediction | Data Science Mini Project"):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12), Inches(0.35))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(11)
    p.font.color.rgb = RGBColor(0x88, 0x88, 0x88)


# ---------------------------------------------------------------- Slide 1
s = add_slide(); set_background(s, NAVY)
box = s.shapes.add_textbox(Inches(1), Inches(2.2), Inches(11.3), Inches(2.6))
tf = box.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.text = "Employee Attrition Prediction Using Machine Learning"
p.font.size = Pt(42); p.font.bold = True; p.font.color.rgb = WHITE
p2 = tf.add_paragraph(); p2.text = "A Simplified, Explainable Data Science Pipeline"
p2.font.size = Pt(22); p2.font.color.rgb = RGBColor(0xB0, 0xC4, 0xDE)
add_notes(s, """
Good [morning/afternoon]. My project predicts which employees are likely to leave a company using
machine learning. I deliberately kept it simple - 12 features, 2 models - so every step can be
explained clearly, and I built a small web app so you can see it make a live prediction. Over the
next 8-10 minutes I'll walk through the problem, the data, my analysis, the model, and the results.
""")

# ---------------------------------------------------------------- Slide 2: Problem
s = add_slide(); set_background(s)
add_title(s, "Problem Statement")
add_bullets(s, [
    "Replacing an employee costs 50-200% of their annual salary (hiring + training + lost productivity).",
    "HR teams usually only learn why someone left AFTER an exit interview - too late to act.",
    "Goal: predict Attrition (Yes/No) BEFORE an employee resigns.",
    "This is a supervised binary classification problem.",
])
add_footer(s)
add_notes(s, "Employee turnover is expensive and disruptive. My project reframes it as a binary classification problem: given an employee's HR data, predict Yes or No for Attrition, early enough for HR to act.")

# ---------------------------------------------------------------- Slide 3: Dataset
s = add_slide(); set_background(s)
add_title(s, "Dataset & Why Only 12 Features")
add_bullets(s, [
    "IBM HR Analytics Employee Attrition dataset (public) - 1,470 employees, 35 raw columns.",
    "I use only 12 hand-picked features - the ones that showed the clearest patterns in EDA.",
    "Fewer features = a simpler model, a simpler app form, and something I can fully explain.",
    "Target: Attrition - 16.1% 'Yes' vs 83.9% 'No' -> an imbalanced classification problem.",
], top=1.8, height=3.0)
add_pic(s, "01_target_distribution.png", left=2.6, top=4.5, width=8.0)
add_footer(s)
add_notes(s, "I used the IBM HR Analytics dataset but deliberately narrowed it from 35 columns down to 12 - keeping only the strongest, most explainable attrition drivers. Only 16% of employees actually left, so I can't rely on accuracy alone.")

# ---------------------------------------------------------------- Slide 4: EDA
s = add_slide(); set_background(s)
add_title(s, "Exploratory Data Analysis - Key Findings")
add_pic(s, "03_attrition_rate_overtime.png", left=0.6, top=1.6, width=6.0)
add_pic(s, "06_correlation_heatmap.png", left=6.9, top=1.6, width=6.0)
add_bullets(s, [
    "OverTime is the single strongest attrition signal (~3x higher attrition rate).",
    "Younger, lower-paid, shorter-tenure employees leave more often.",
], top=5.9, height=1.2, size=17)
add_footer(s)
add_notes(s, "The clearest finding: overtime workers leave at roughly 3 times the rate of others. The correlation heatmap shows tenure-related features move together, as you'd expect.")

# ---------------------------------------------------------------- Slide 5: Feature Engineering
s = add_slide(); set_background(s)
add_title(s, "Feature Engineering")
add_bullets(s, [
    "Label Encoding for OverTime (binary: Yes/No -> 1/0).",
    "One-Hot Encoding for MaritalStatus and Department (multi-category).",
    "StandardScaler for the 9 numeric features (mean 0, std 1).",
    "All bundled into ONE scikit-learn Pipeline, so the app reuses the exact same preprocessing automatically.",
])
add_pic(s, "07_scaling_demo.png", left=7.4, top=1.7, width=5.4)
add_footer(s)
add_notes(s, "I encoded the categorical columns correctly by cardinality and scaled the numeric ones. The key design choice: everything lives inside one scikit-learn Pipeline object, so the Streamlit app doesn't need to duplicate any preprocessing logic.")

# ---------------------------------------------------------------- Slide 6: Feature Selection
s = add_slide(); set_background(s)
add_title(s, "Feature Selection")
add_pic(s, "08_correlation_with_target.png", left=3.0, top=1.7, width=7.3)
add_bullets(s, [
    "Since only 12 strong features were chosen up front, heavy feature-selection algorithms weren't needed.",
    "A quick correlation check confirmed all 12 relate meaningfully to attrition -> all 12 kept.",
], top=5.9, height=1.3, size=17)
add_footer(s)
add_notes(s, "Because I already hand-picked the 12 strongest features during EDA, I only needed a lightweight correlation check to confirm they were all worth keeping - no need for heavier methods like RFE.")

# ---------------------------------------------------------------- Slide 7: Models
s = add_slide(); set_background(s)
add_title(s, "Machine Learning Models")
add_bullets(s, [
    "Baseline: Logistic Regression (class_weight='balanced') - simple, fast, interpretable.",
    "Advanced: Random Forest (class_weight='balanced') - ensemble of trees, captures non-linearity.",
    "Only 2 models, on purpose - enough to show simple vs complex without overcomplicating the story.",
])
add_pic(s, "11_roc_curve_comparison.png", left=7.7, top=1.8, width=5.1)
add_footer(s)
add_notes(s, "I trained just two models - a Logistic Regression baseline and a Random Forest - deliberately keeping it to two so I can explain both in depth rather than juggling four models.")

# ---------------------------------------------------------------- Slide 8: Tuning
s = add_slide(); set_background(s)
add_title(s, "Hyperparameter Tuning")
add_bullets(s, [
    "GridSearchCV with 5-fold cross-validation, tuning the better model by ROC-AUC.",
    "For Logistic Regression: searched regularization strength C over [0.01, 0.1, 1, 10].",
    "Lesson learned: tuning improved the CV score, but I still compared ALL models on the same "
    "held-out test set before picking the final one - tuning doesn't automatically win.",
])
add_footer(s)
add_notes(s, "I used GridSearchCV to tune hyperparameters, but the real lesson here is discipline: I re-checked every model on the same test set at the end instead of assuming the tuned model was automatically best.")

# ---------------------------------------------------------------- Slide 9: Results
s = add_slide(); set_background(s)
add_title(s, "Results")
add_bullets(s, [
    f"Final model: {best_row['Model']}.",
    f"Accuracy {best_row['Accuracy']:.1%} | Precision {best_row['Precision']:.1%} | Recall {best_row['Recall']:.1%} | "
    f"F1 {best_row['F1_Score']:.3f} | ROC-AUC {best_row['ROC_AUC']:.3f}",
    "Chosen for the best ROC-AUC + strong Recall on actual leavers - more useful to HR than raw accuracy.",
], top=1.7, height=2.4)
add_pic(s, "13_feature_importance.png", left=2.8, top=4.0, width=7.5)
add_footer(s)
add_notes(s, "The final model was chosen for the best ROC-AUC and strong recall on real leavers, not the highest raw accuracy - because catching actual leavers matters more to HR than being right about the majority who stay.")

# ---------------------------------------------------------------- Slide 10: Live Demo / App
s = add_slide(); set_background(s)
add_title(s, "Live Demo: Streamlit App")
add_bullets(s, [
    "app.py - a simple web form: enter an employee's 12 details, click Predict.",
    "Instantly shows High/Low Attrition Risk + a probability percentage.",
    "Loads the exact saved Pipeline (models/attrition_pipeline.pkl) - same model, same preprocessing.",
    "Run locally with: streamlit run app.py",
])
add_footer(s)
add_notes(s, "This is the part I'm most excited to show live: a simple web app where I can type in an employee's details and get an instant prediction, using the exact same trained model from the notebook.")

# ---------------------------------------------------------------- Slide 11: Business Insights
s = add_slide(); set_background(s)
add_title(s, "Business Insights")
add_bullets(s, [
    "Overtime workers leave ~3x more often - the #1 driver.",
    "Low income, low satisfaction, and short tenure all raise attrition risk.",
    "Sales department shows the highest attrition; single employees leave more often.",
    "Longer commute distance and more prior employers both raise risk.",
], size=19)
add_footer(s)
add_notes(s, "These insights come straight out of the EDA and the model's feature importance - overtime, pay, satisfaction, and tenure dominate the picture.")

# ---------------------------------------------------------------- Slide 12: Recommendations
s = add_slide(); set_background(s)
add_title(s, "Recommendations for HR")
add_bullets(s, [
    "Cap/monitor overtime for at-risk roles.",
    "Review pay for the lowest earners.",
    "Strengthen onboarding for the first 1-3 years.",
    "Run regular satisfaction surveys and act on low scores.",
    "Use the app quarterly to flag high-risk employees proactively.",
], size=19)
add_footer(s)
add_notes(s, "Five concrete, actionable recommendations directly traceable back to the model's findings.")

# ---------------------------------------------------------------- Slide 13: Conclusion
s = add_slide(); set_background(s, NAVY)
add_title(s, "Conclusion", color=WHITE)
add_bullets(s, [
    "A simplified, fully explainable pipeline: 12 features -> 2 models -> tuning -> live app.",
    f"Final model: ROC-AUC {best_row['ROC_AUC']:.2f}, catches {best_row['Recall']:.0%} of employees who actually leave.",
    "OverTime, income, tenure, and satisfaction are the strongest, most actionable drivers.",
    "A working Streamlit app turns the model into something HR could actually use.",
], color=WHITE)
add_footer(s)
add_notes(s, "To summarize: I kept this project simple on purpose, built something I can defend end-to-end, and turned it into a working app rather than leaving it inside a notebook. Thank you - happy to take questions.")

prs.save(str(PRES_DIR / "Employee_Attrition_Presentation.pptx"))
print(f"Saved presentation/Employee_Attrition_Presentation.pptx with {len(prs.slides)} slides")
