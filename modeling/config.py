"""
Shared configuration and utility functions for all modeling scripts.
Import this from any script in the modeling/ folder.
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    brier_score_loss, log_loss, precision_recall_curve,
    roc_curve, classification_report
)

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "prepared_data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Load prepared data ──────────────────────────────────────────────────────
def load_flat_data():
    """Load tabular (flat) features + labels from CSV."""
    train = pd.read_csv(DATA_DIR / "train_flat.csv")
    val   = pd.read_csv(DATA_DIR / "val_flat.csv")
    test  = pd.read_csv(DATA_DIR / "test_flat.csv")

    # Feature columns = everything except patient_id, date, voc_today
    feat_cols = [c for c in train.columns if c not in ['patient_id', 'date', 'voc_today']]

    X_train = train[feat_cols].values.astype(np.float32)
    X_val   = val[feat_cols].values.astype(np.float32)
    X_test  = test[feat_cols].values.astype(np.float32)
    y_train = train['voc_today'].values.astype(np.int32)
    y_val   = val['voc_today'].values.astype(np.int32)
    y_test  = test['voc_today'].values.astype(np.int32)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_seq_data():
    """Load sequence (windowed) features + labels."""
    X_train = np.load(DATA_DIR / "X_train_seq.npy")
    X_val   = np.load(DATA_DIR / "X_val_seq.npy")
    X_test  = np.load(DATA_DIR / "X_test_seq.npy")
    # Labels from CSV
    train = pd.read_csv(DATA_DIR / "train_flat.csv")
    val   = pd.read_csv(DATA_DIR / "val_flat.csv")
    test  = pd.read_csv(DATA_DIR / "test_flat.csv")
    y_train = train['voc_today'].values.astype(np.int32)
    y_val   = val['voc_today'].values.astype(np.int32)
    y_test  = test['voc_today'].values.astype(np.int32)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_class_weights():
    """Load pre-computed class weights from CSV."""
    cw = pd.read_csv(DATA_DIR / "class_weights.csv")
    return cw.iloc[0].to_dict()


def load_feature_names():
    """Load feature name list from CSV."""
    return pd.read_csv(DATA_DIR / "feature_names.csv")


def load_splits_info():
    """Load split metadata from CSV."""
    return pd.read_csv(DATA_DIR / "splits_info.csv")


# ── Evaluation ──────────────────────────────────────────────────────────────
def find_best_threshold(y_true, y_prob, metric='f1'):
    """Find optimal classification threshold on validation set."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    if metric == 'f1':
        best_idx = np.argmax(f1s)
    elif metric == 'recall_at_precision':
        # Find threshold giving best recall where precision >= 5%
        valid = precisions >= 0.05
        if valid.any():
            best_idx = np.argmax(recalls * valid)
        else:
            best_idx = np.argmax(f1s)
    return thresholds[best_idx] if best_idx < len(thresholds) else 0.5


def evaluate_model(y_true, y_prob, threshold=0.5, model_name="Model"):
    """Compute all evaluation metrics. Returns dict."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        'model': model_name,
        'threshold': float(threshold),
        'auc_roc': float(roc_auc_score(y_true, y_prob)),
        'auc_pr': float(average_precision_score(y_true, y_prob)),
        'sensitivity': float(recall_score(y_true, y_pred, zero_division=0)),
        'specificity': float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'log_loss': float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))),
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
    }
    return metrics


def print_metrics(metrics):
    """Pretty-print evaluation metrics."""
    print(f"\n  {'='*50}")
    print(f"  {metrics['model']} (threshold={metrics['threshold']:.3f})")
    print(f"  {'='*50}")
    print(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")
    print(f"  AUC-PR:      {metrics['auc_pr']:.4f}")
    print(f"  Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"  Specificity: {metrics['specificity']:.4f}")
    print(f"  Precision:   {metrics['precision']:.4f}")
    print(f"  F1:          {metrics['f1']:.4f}")
    print(f"  Brier:       {metrics['brier']:.4f}")
    print(f"  Log Loss:    {metrics['log_loss']:.4f}")
    print(f"  TP={metrics['tp']}  FP={metrics['fp']}  TN={metrics['tn']}  FN={metrics['fn']}")


def save_results(metrics, y_prob, model_name, model_obj=None):
    """Save metrics CSV + predicted probabilities CSV + optionally the model."""
    safe_name = model_name.lower().replace(' ', '_').replace('-', '_')
    # Metrics as CSV (one row)
    pd.DataFrame([metrics]).to_csv(RESULTS_DIR / f"{safe_name}_metrics.csv", index=False)
    # Probabilities as CSV
    pd.DataFrame({'predicted_probability': y_prob}).to_csv(
        RESULTS_DIR / f"{safe_name}_probs_test.csv", index=False
    )
    # Model object
    if model_obj is not None:
        with open(RESULTS_DIR / f"{safe_name}_model.pkl", 'wb') as f:
            pickle.dump(model_obj, f)
    print(f"  ✓ Saved: {safe_name}_metrics.csv, {safe_name}_probs_test.csv")
