"""
02 — Gradient Boosting: XGBoost, LightGBM, CatBoost
Uses flat (non-sequence) data. Cost-sensitive, threshold tuning on val.
"""

import sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))

from config import (
    load_flat_data, load_class_weights,
    find_best_threshold, evaluate_model, print_metrics, save_results
)
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# ── Load data ───────────────────────────────────────────────────────────────
X_train, X_val, X_test, y_train, y_val, y_test = load_flat_data()
cw = load_class_weights()
pos_weight = cw['pos_weight']
print(f"Data loaded — Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Class weight (pos): {pos_weight:.2f}")


def train_and_evaluate(model, name, predict_fn=None):
    """Fit, tune threshold on val, evaluate on test."""
    print(f"\n{'#'*60}\n  Training: {name}\n{'#'*60}")

    if predict_fn is None:
        predict_fn = lambda m, X: m.predict_proba(X)[:, 1]

    # Probabilities
    prob_val  = predict_fn(model, X_val)
    prob_test = predict_fn(model, X_test)

    # Tune threshold on validation set
    best_thr = find_best_threshold(y_val, prob_val, metric='f1')
    print(f"  Best threshold (val): {best_thr:.4f}")

    # Evaluate on TEST
    metrics = evaluate_model(y_test, prob_test, threshold=best_thr, model_name=name)
    print_metrics(metrics)
    save_results(metrics, prob_test, name, model_obj=model)
    return metrics


# ═══════════════════════════════════════════════════════════════════════════
#  1. XGBoost
# ═══════════════════════════════════════════════════════════════════════════
xgb_model = xgb.XGBClassifier(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=pos_weight,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    eval_metric='aucpr',
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=50
)
xgb_metrics = train_and_evaluate(xgb_model, "XGBoost")


# ═══════════════════════════════════════════════════════════════════════════
#  2. LightGBM
# ═══════════════════════════════════════════════════════════════════════════
lgb_model = lgb.LGBMClassifier(
    n_estimators=1000,
    max_depth=7,
    learning_rate=0.05,
    scale_pos_weight=pos_weight,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric='average_precision',
    callbacks=[lgb.early_stopping(50, verbose=True), lgb.log_evaluation(50)]
)
lgb_metrics = train_and_evaluate(lgb_model, "LightGBM")


# ═══════════════════════════════════════════════════════════════════════════
#  3. CatBoost
# ═══════════════════════════════════════════════════════════════════════════
cb_model = CatBoostClassifier(
    iterations=1000,
    depth=6,
    learning_rate=0.05,
    scale_pos_weight=pos_weight,
    l2_leaf_reg=3.0,
    random_seed=42,
    eval_metric='PRAUC',
    early_stopping_rounds=50,
    verbose=100,
    thread_count=-1
)
cb_model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)
cb_metrics = train_and_evaluate(cb_model, "CatBoost")


# ═══════════════════════════════════════════════════════════════════════════
#  Summary
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n\n{'='*60}")
print("  BOOSTING MODELS SUMMARY")
print(f"{'='*60}")
for m in [xgb_metrics, lgb_metrics, cb_metrics]:
    print(f"  {m['model']:25s}  AUC-PR={m['auc_pr']:.4f}  F1={m['f1']:.4f}  Sens={m['sensitivity']:.4f}")
print(f"{'='*60}")
print("Done ✓")
