"""Central path configuration shared by notebooks and scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT.parent / "Submission Documents"

DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
IMAGES_DIR = SUBMISSION_DIR / "images"
REPORT_DIR = SUBMISSION_DIR / "report"
PRESENTATION_DIR = SUBMISSION_DIR / "presentation"

RAW_CSV = DATASET_DIR / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
SELECTED_CSV = DATASET_DIR / "selected_12_features.csv"
FINAL_FEATURES_CSV = SELECTED_CSV  # kept for backward-compat with helper functions

RANDOM_STATE = 42
TARGET = "Attrition"

for d in (DATASET_DIR, MODELS_DIR, IMAGES_DIR, REPORT_DIR, PRESENTATION_DIR):
    d.mkdir(parents=True, exist_ok=True)
