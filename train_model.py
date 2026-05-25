"""
FORM / ReleasePoint — Model Training
=====================================
Reads features.csv, trains a gradient boosting classifier,
evaluates it, and saves the model + a SHAP feature importance chart.

Usage:
    python train_model.py --features features.csv
"""

import argparse
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             classification_report, roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Feature columns ────────────────────────────────────────
FEATURE_COLS = [
    "elbow_angle_setpoint",
    "elbow_angle_release",
    "elbow_vertical_offset",
    "wrist_snap_magnitude",
    "release_height_norm",
    "knee_angle_r_setpoint",
    "knee_angle_l_setpoint",
    "leg_drive_symmetry",
    "shoulder_levelness",
    "hip_sway_range",
    "stance_width_norm",
    "shot_duration_frames",
    "velocity_smoothness",
    "release_angle_deg",
]

def train(features_path):
    # ── Load data ──────────────────────────────
    df = pd.read_csv(features_path)
    print(f"Loaded {len(df)} shots  |  Makes: {(df.outcome==1).sum()}  Misses: {(df.outcome==0).sum()}")

    # Drop low-confidence shots
    before = len(df)
    df = df[df["low_confidence"] == False].reset_index(drop=True)
    if len(df) < before:
        print(f"Dropped {before - len(df)} low-confidence shots → {len(df)} remaining")

    # ── Features & labels ──────────────────────
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df["outcome"].values

    # Impute missing values with column median
    for col in X.columns:
        X[col] = X[col].fillna(X[col].median())

    print(f"\nFeatures used: {len(available)}")
    print(f"Missing values after imputation: {X.isna().sum().sum()}")

    # ── Model pipeline ─────────────────────────
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        ))
    ])

    # ── Cross-validation ───────────────────────
    print("\n── Cross-validation (5-fold) ──────────────")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    auc_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    acc_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

    print(f"AUC-ROC : {auc_scores.mean():.3f} ± {auc_scores.std():.3f}")
    print(f"Accuracy: {acc_scores.mean():.3f} ± {acc_scores.std():.3f}")

    # ── Train final model on all data ──────────
    model.fit(X, y)
    y_pred  = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    print("\n── Training set performance ───────────────")
    print(f"AUC-ROC : {roc_auc_score(y, y_proba):.3f}")
    print(f"Accuracy: {accuracy_score(y, y_pred):.3f}")
    print("\nClassification report:")
    print(classification_report(y, y_pred, target_names=["Miss", "Make"]))

    # ── Save model ─────────────────────────────
    with open("model.pkl", "wb") as f:
        pickle.dump({"model": model, "feature_cols": available}, f)
    print("✓ Model saved → model.pkl")

    # ── ROC curve ─────────────────────────────
    fpr, tpr, _ = roc_curve(y, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#E8611A", lw=2,
             label=f"AUC = {roc_auc_score(y, y_proba):.3f}")
    plt.plot([0,1],[0,1], "k--", lw=1, alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Free Throw Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.close()
    print("✓ ROC curve saved → roc_curve.png")

    # ── SHAP feature importance ────────────────
    print("\nComputing SHAP values...")
    clf       = model.named_steps["clf"]
    X_scaled  = pd.DataFrame(
        model.named_steps["scaler"].transform(X),
        columns=available
    )
    explainer  = shap.TreeExplainer(clf)
    shap_vals  = explainer.shap_values(X_scaled)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_vals, X_scaled, plot_type="bar",
                      show=False, color="#E8611A")
    plt.title("Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig("shap_importance.png", dpi=150)
    plt.close()
    print("✓ SHAP chart saved → shap_importance.png")

    # ── Print top features ─────────────────────
    mean_shap = np.abs(shap_vals).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": available,
        "importance": mean_shap
    }).sort_values("importance", ascending=False)

    print("\n── Top features by SHAP importance ────────")
    for _, row in importance_df.iterrows():
        bar = "█" * int(row.importance * 300)
        print(f"  {row.feature:<30} {bar} ({row.importance:.4f})")

    # ── Sample predictions ─────────────────────
    print("\n── Sample predictions ──────────────────────")
    print(f"{'Shot':<10} {'Actual':<10} {'Predicted P(make)':<20}")
    print("-" * 40)
    for idx in range(min(10, len(df))):
        actual = "Make ✓" if y[idx] == 1 else "Miss ✗"
        prob   = y_proba[idx]
        print(f"  {df['video_file'].iloc[idx]:<10} {actual:<10} {prob:.2f}")

    print("\n✓ Done! Your model is trained and ready.")
    print("  Next step: run the live prediction app.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.csv")
    args = parser.parse_args()
    train(args.features)
