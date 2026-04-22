"""
01 — Tabular Baselines: Logistic Regression, Decision Tree, Random Forest
Uses flat (non-sequence) data. Cost-sensitive learning, threshold tuning on val.
"""

import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))

from config import (
    load_flat_data, load_class_weights,
    find_best_threshold, evaluate_model, print_metrics, save_results
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# ── Load data ───────────────────────────────────────────────────────────────
X_train, X_val, X_test, y_train, y_val, y_test = load_flat_data()
cw = load_class_weights()
pos_weight = cw['pos_weight']
print(f"Data loaded — Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Class weight (pos): {pos_weight:.2f}")


def train_and_evaluate(model, name):
    """Fit, tune threshold on val, evaluate on test."""
    print(f"\n{'#'*60}\n  Training: {name}\n{'#'*60}")
    model.fit(X_train, y_train)

    # Probabilities
    prob_val  = model.predict_proba(X_val)[:, 1]
    prob_test = model.predict_proba(X_test)[:, 1]

    # Tune threshold on validation set
    best_thr = find_best_threshold(y_val, prob_val, metric='f1')
    print(f"  Best threshold (val): {best_thr:.4f}")

    # Evaluate on TEST
    metrics = evaluate_model(y_test, prob_test, threshold=best_thr, model_name=name)
    print_metrics(metrics)
    save_results(metrics, prob_test, name, model_obj=model)
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  1. Logistic Regression
# ═══════════════════════════════════════════════════════════════════════════
lr = LogisticRegression(
    class_weight='balanced',
    max_iter=2000,
    solver='lbfgs',
    C=1.0,
    random_state=42,
    n_jobs=-1
)
lr_metrics = train_and_evaluate(lr, "Logistic Regression")


# ═══════════════════════════════════════════════════════════════════════════
#  2. Decision Tree
# ═══════════════════════════════════════════════════════════════════════════
dt = DecisionTreeClassifier(
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=50,
    random_state=42
)
dt_metrics = train_and_evaluate(dt, "Decision Tree")


# ═══════════════════════════════════════════════════════════════════════════
#  3. Random Forest
# ═══════════════════════════════════════════════════════════════════════════
rf = RandomForestClassifier(
    n_estimators=500,
    class_weight='balanced',
    max_depth=15,
    min_samples_leaf=20,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)
rf_metrics = train_and_evaluate(rf, "Random Forest")


# ═══════════════════════════════════════════════════════════════════════════
#  Summary
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  TABULAR BASELINES SUMMARY")
print(f"{'='*60}")
for m in [lr_metrics, dt_metrics, rf_metrics]:
    print(f"  {m['model']:25s}  AUC-PR={m['auc_pr']:.4f}  F1={m['f1']:.4f}  Sens={m['sensitivity']:.4f}")
print(f"{'='*60}")
print("Done ✓")
