"""
Threshold Sweep: Re-evaluate all 12 models at thresholds 0.50 → 0.30
Uses saved probability CSVs — no retraining needed.
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from config import RESULTS_DIR, DATA_DIR, evaluate_model
from pathlib import Path

# ── Load test labels ────────────────────────────────────────────────────────
test = pd.read_csv(DATA_DIR / "test_flat.csv")
y_test = test['voc_today'].values.astype(np.int32)

# ── Discover all model probability files ────────────────────────────────────
prob_files = sorted(RESULTS_DIR.glob("*_probs_test.csv"))
print(f"Found {len(prob_files)} model probability files\n")

# ── Thresholds to test ──────────────────────────────────────────────────────
thresholds = [0.50, 0.45, 0.40, 0.35, 0.30]

# ── Sweep ───────────────────────────────────────────────────────────────────
all_rows = []

for pf in prob_files:
    # Derive model name from filename: e.g. "xgboost_probs_test.csv" → "XGBoost"
    raw_name = pf.stem.replace("_probs_test", "")
    # Read the metrics CSV to get the proper model name
    metrics_file = RESULTS_DIR / f"{raw_name}_metrics.csv"
    if metrics_file.exists():
        model_name = pd.read_csv(metrics_file)['model'].iloc[0]
    else:
        model_name = raw_name.replace('_', ' ').title()

    y_prob = pd.read_csv(pf)['predicted_probability'].values

    for t in thresholds:
        m = evaluate_model(y_test, y_prob, threshold=t, model_name=model_name)
        m['threshold'] = t
        all_rows.append(m)

df = pd.DataFrame(all_rows)

# ── Print results per threshold ─────────────────────────────────────────────
for t in thresholds:
    subset = df[df['threshold'] == t].sort_values('f1', ascending=False)
    print(f"\n{'#'*70}")
    print(f"  THRESHOLD = {t:.2f}")
    print(f"{'#'*70}")
    print(f"  {'Model':<25s} {'AUC-PR':>8s} {'F1':>8s} {'Sens':>8s} {'Spec':>8s} {'Prec':>8s} {'TP':>6s} {'FP':>6s}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6}")
    for _, row in subset.iterrows():
        print(f"  {row['model']:<25s} {row['auc_pr']:>8.4f} {row['f1']:>8.4f} "
              f"{row['sensitivity']:>8.4f} {row['specificity']:>8.4f} "
              f"{row['precision']:>8.4f} {row['tp']:>6.0f} {row['fp']:>6.0f}")

# ── Best model at each threshold ────────────────────────────────────────────
print(f"\n\n{'='*70}")
print(f"  BEST MODEL PER THRESHOLD (by F1)")
print(f"{'='*70}")
for t in thresholds:
    subset = df[df['threshold'] == t]
    best = subset.loc[subset['f1'].idxmax()]
    print(f"  Threshold={t:.2f}:  {best['model']:<25s}  F1={best['f1']:.4f}  "
          f"Sens={best['sensitivity']:.4f}  Prec={best['precision']:.4f}")

print(f"\n{'='*70}")
print(f"  BEST MODEL PER THRESHOLD (by Sensitivity)")
print(f"{'='*70}")
for t in thresholds:
    subset = df[df['threshold'] == t]
    best = subset.loc[subset['sensitivity'].idxmax()]
    print(f"  Threshold={t:.2f}:  {best['model']:<25s}  Sens={best['sensitivity']:.4f}  "
          f"F1={best['f1']:.4f}  TP={best['tp']:.0f}/{int(y_test.sum())}")

# ── Save full sweep to CSV ──────────────────────────────────────────────────
df.to_csv(RESULTS_DIR / "threshold_sweep.csv", index=False)
print(f"\n✓ Full sweep saved: threshold_sweep.csv")
print("Done ✓")
