"""
Model Retraining Script
Trains XGBoost (scorer), Logistic Regression (classifier), and K-Means (segmenter)
from the training dataset, validates, and saves .pkl files.

Usage:
    python retrain.py
"""

import sys
import io
import os
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

_APP_DIR = Path(__file__).resolve().parent

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings('ignore')

from evaluation_engine import (
    CandidateSkillScorer,
    ProblemSolvingClassifier,
    CandidateSegmenter,
)

# 11 features used by all models
FEATURE_COLUMNS = [
    'easy_count', 'medium_count', 'hard_count', 'depth_score',
    'topic_diversity', 'consistency', 'attempt_quality', 'recency',
    'growth_rate', 'learning_fit_quality', 'difficulty_progression'
]


def retrain(dataset_path: str = None):
    """Load data, train all 3 models, validate, save."""
    if dataset_path is None:
        dataset_path = str(_APP_DIR / 'csv_files' / 'training_dataset_v2.csv')

    print("=" * 80)
    print("MODEL RETRAINING")
    print("=" * 80)

    # --- Load ---
    df = pd.read_csv(dataset_path)
    print(f"\nDataset: {len(df)} samples, {len(df.columns)} columns")
    print(f"Label distribution:")
    for cls, count in df['label_class'].value_counts().sort_index().items():
        print(f"  Class {cls}: {count:4d} ({count / len(df) * 100:5.1f}%)")

    # --- Prepare ---
    X = df[FEATURE_COLUMNS].copy()
    y_score = df['label_score'].copy()
    y_class = df['label_class'].copy()

    X_train, X_test, ys_train, ys_test, yc_train, yc_test = train_test_split(
        X, y_score, y_class, test_size=0.2, random_state=42
    )
    # Pass raw DataFrames — each model wrapper scales internally
    X_train_df = pd.DataFrame(X_train.values, columns=FEATURE_COLUMNS)
    X_test_df = pd.DataFrame(X_test.values, columns=FEATURE_COLUMNS)

    print(f"\nTrain: {len(X_train_df)},  Test: {len(X_test_df)}")

    # --- XGBoost Scorer ---
    print("\n[1/3] Training XGBoost regressor...")
    scorer = CandidateSkillScorer()
    scorer.train(X_train_df, ys_train)

    pred_train = scorer.predict(X_train_df)
    pred_test = scorer.predict(X_test_df)
    print(f"  Train MAE: {mean_absolute_error(ys_train, pred_train):.4f}")
    print(f"  Test  MAE: {mean_absolute_error(ys_test, pred_test):.4f}")
    print(f"  Test RMSE: {np.sqrt(mean_squared_error(ys_test, pred_test)):.4f}")

    # --- Logistic Regression Classifier ---
    print("\n[2/3] Training Logistic Regression classifier...")
    classifier = ProblemSolvingClassifier(class_weight='balanced')
    classifier.train(X_train_df, yc_train)

    print(f"  Train Accuracy: {accuracy_score(yc_train, classifier.predict(X_train_df)):.4f}")
    print(f"  Test  Accuracy: {accuracy_score(yc_test, classifier.predict(X_test_df)):.4f}")

    # --- K-Means Segmenter ---
    print("\n[3/3] Training K-Means segmenter...")
    segmenter = CandidateSegmenter(n_clusters=4)
    segmenter.train(X_train_df)

    # Labels are auto-assigned by composite score (volume + depth + progression)
    print(f"  Cluster labels:")
    if segmenter.cluster_labels:
        for cid, label in segmenter.cluster_labels.items():
            print(f"    Cluster {cid} -> {label}")

    # --- Consistency check ---
    print("\n[Check] 10 random training samples:")
    idx = np.random.choice(len(X_train_df), 10, replace=False)
    xr = X_train_df.iloc[idx]
    xgb_p = scorer.predict(xr)
    lgr_p = classifier.predict(xr)
    km_p = segmenter.predict(xr)
    yc_r = yc_train.iloc[idx].values

    mismatches = 0
    print(f"  {'XGB Score':>10s}  {'LR Class':>8s}  {'True':>5s}  {'Segment':<22s}  Status")
    print(f"  {'-'*65}")
    for i in range(10):
        expected = 2 if xgb_p[i] >= 70 else (1 if xgb_p[i] >= 45 else 0)
        ok = lgr_p[i] == expected or lgr_p[i] == yc_r[i]
        if not ok:
            mismatches += 1
        seg = segmenter.get_cluster_label(km_p[i])
        status = "OK" if ok else "MISMATCH"
        print(f"  {xgb_p[i]:>10.2f}  {lgr_p[i]:>8d}  {yc_r[i]:>5d}  {seg:<22s}  {status}")
    print(f"  Mismatches: {mismatches}/10")

    # --- Save ---
    print("\nSaving models...")
    scorer.save(str(_APP_DIR / 'scorer.pkl'))
    classifier.save(str(_APP_DIR / 'classifier.pkl'))
    segmenter.save(str(_APP_DIR / 'segmenter.pkl'))
    print("  scorer.pkl, classifier.pkl, segmenter.pkl saved.")

    # --- Verify load ---
    s2 = CandidateSkillScorer(); s2.load(str(_APP_DIR / 'scorer.pkl'))
    c2 = ProblemSolvingClassifier(); c2.load(str(_APP_DIR / 'classifier.pkl'))
    g2 = CandidateSegmenter(); g2.load(str(_APP_DIR / 'segmenter.pkl'))
    print(f"  Verified: scorer={s2.is_trained}, classifier={c2.is_trained}, segmenter={g2.is_trained}")

    print("\n" + "=" * 80)
    print("RETRAINING COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    retrain()
