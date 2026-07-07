"""Reusable modelling helpers: training, evaluation, tuning, PCA, and comparison."""
import time
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix, classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = ["#2E86AB", "#E63946", "#2A9D8F", "#F4A261", "#8E44AD"]


def train_and_time(model, X_train, y_train):
    """Fit a model and return it together with training time in seconds."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - start


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Compute the full metric suite for a fitted classifier and time the prediction step."""
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time = time.perf_counter() - start

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1_Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_proba),
        "Prediction_Time_s": pred_time,
    }
    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, model_name, images_dir, name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    ax.set_title(f"Confusion Matrix - {model_name}", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(images_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curves(results_dict, y_test, images_dir, name="roc_curves_comparison"):
    """results_dict: {model_name: y_proba}"""
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, (model_name, y_proba) in enumerate(results_dict.items()):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})", color=PALETTE[i % len(PALETTE)], linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", label="Random Guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(images_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def estimate_model_size_kb(model, tmp_path):
    """Serialize the model to disk with joblib and return the file size in KB."""
    joblib.dump(model, tmp_path)
    size_kb = tmp_path.stat().st_size / 1024
    return round(size_kb, 2)


def plot_model_comparison(comparison_df, images_dir, name="model_comparison_bars"):
    metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    fig, ax = plt.subplots(figsize=(11, 6))
    comparison_df.set_index("Model")[metrics].plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_title("Model Performance Comparison", fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(images_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(importance_df, images_dir, name, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    top = importance_df.head(15).sort_values(importance_df.columns[1])
    ax.barh(top.iloc[:, 0], top.iloc[:, 1], color=PALETTE[2])
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(images_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def plot_pca_explained_variance(pca, images_dir, name="pca_explained_variance"):
    fig, ax = plt.subplots(figsize=(8, 5))
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    ax.plot(range(1, len(cum_var) + 1), cum_var, marker="o", color=PALETTE[0])
    ax.axhline(0.9, color=PALETTE[1], linestyle="--", label="90% variance")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA - Cumulative Explained Variance", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(images_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig
