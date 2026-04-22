"""
SCD VOC Forecasting — Phase 2: Data Preparation for Time-Series Modeling
==========================================================================
Creates properly split, scaled, and windowed datasets for both
tabular (flat) and sequence (LSTM/GRU/CNN/Transformer) models.

Output structure:
  prepared_data/
    splits_info.json          — split boundaries and metadata
    X_train_flat.npy          — tabular features (latest day only)
    X_val_flat.npy
    X_test_flat.npy
    y_train.npy               — binary labels (shared by flat + seq)
    y_val.npy
    y_test.npy
    X_train_seq.npy           — sequence features (window_size × features)
    X_val_seq.npy
    X_test_seq.npy
    patient_train.npy         — patient IDs per sample
    patient_val.npy
    patient_test.npy
    date_train.npy            — date of prediction target
    date_val.npy
    date_test.npy
    scaler.pkl                — fitted StandardScaler
    feature_names.json        — ordered feature names
    class_weights.json        — computed class weights
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────────
OUT = Path("prepared_data")
OUT.mkdir(exist_ok=True)

WINDOW_SIZE = 14        # 14-day lookback window
TRAIN_END = '2022-12-31'
VAL_END = '2024-06-30'
# Test: 2024-07-01 → 2026-04-01

# Features to scale (numerical continuous)
# Binary / ordinal features left unscaled
# DROPPED: genotype, severity_code, hydroxyurea, age, base_voc_rate — constant per patient (no temporal signal)
DROP_FEATURES = ['genotype', 'severity_code', 'hydroxyurea', 'age', 'base_voc_rate']
BINARY_FEATURES = ['cold_day', 'high_wind', 'heat_dehydration_risk']
ORDINAL_FEATURES = ['season_code', 'month']
ID_COLS = ['patient_id', 'date']
TARGET = 'voc_today'

print("=" * 70)
print("PHASE 2: DATA PREPARATION FOR TIME-SERIES MODELING")
print("=" * 70)

# ── 2.0: Load & Sort by DATE first, then patient ──────────────────────────
print("\n[2.0] Loading dataset...")
df = pd.read_csv("data/scd_voc_dataset.csv", parse_dates=['date'])
df = df.sort_values(['date', 'patient_id']).reset_index(drop=True)
print(f"  Shape: {df.shape}")
print(f"  Patients: {df['patient_id'].nunique()}")
print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
print(f"  Ordering: by DATE first, then patient_id (chronological cross-section)")

# Drop constant features
print(f"\n  Dropping constant features: {DROP_FEATURES}")
df = df.drop(columns=DROP_FEATURES)
print(f"  Shape after drop: {df.shape}")

# ── 2.1: Define Feature Groups ─────────────────────────────────────────────
print("\n[2.1] Defining feature groups...")

# All features to use (excluding ID cols and target)
all_features = [c for c in df.columns if c not in ID_COLS + [TARGET]]

# Identify which are continuous (will be scaled)
continuous_features = [c for c in all_features
                       if c not in BINARY_FEATURES + ORDINAL_FEATURES]

print(f"  Total features: {len(all_features)}")
print(f"  Continuous (will scale): {len(continuous_features)}")
print(f"  Binary (no scale): {len(BINARY_FEATURES)}")
print(f"  Ordinal (no scale): {len(ORDINAL_FEATURES)}")
print(f"  Feature order: {all_features[:5]}...{all_features[-5:]}")

# ── 2.2: Temporal Train/Val/Test Split ──────────────────────────────────────
print("\n[2.2] Temporal Train/Validation/Test split...")
print(f"  Train: start → {TRAIN_END}")
print(f"  Val:   {TRAIN_END} < date ≤ {VAL_END}")
print(f"  Test:  {VAL_END} < date → end")

train_mask = df['date'] <= TRAIN_END
val_mask = (df['date'] > TRAIN_END) & (df['date'] <= VAL_END)
test_mask = df['date'] > VAL_END

for name, mask in [('Train', train_mask), ('Val', val_mask), ('Test', test_mask)]:
    subset = df[mask]
    n = len(subset)
    n_voc = subset[TARGET].sum()
    rate = subset[TARGET].mean() * 100
    dates = f"{subset['date'].min().date()} → {subset['date'].max().date()}"
    print(f"  {name:5s}: {n:>7,} rows | {n_voc:>5,} VOC ({rate:.2f}%) | {dates}")

# ── 2.3: Feature Scaling ───────────────────────────────────────────────────
print("\n[2.3] Fitting StandardScaler on training data only...")

scaler = StandardScaler()
# Fit ONLY on training data
scaler.fit(df.loc[train_mask, continuous_features])

# Transform all data — cast continuous cols to float first to avoid dtype issues
df_scaled = df.copy()
df_scaled[continuous_features] = df_scaled[continuous_features].astype(np.float64)
for split_mask in [train_mask, val_mask, test_mask]:
    df_scaled.loc[split_mask, continuous_features] = scaler.transform(
        df.loc[split_mask, continuous_features]
    )

# Verify scaling on train
train_means = df_scaled.loc[train_mask, continuous_features].mean()
train_stds = df_scaled.loc[train_mask, continuous_features].std()
print(f"  Train scaled means: min={train_means.min():.4f}, max={train_means.max():.4f} (should be ~0)")
print(f"  Train scaled stds:  min={train_stds.min():.4f}, max={train_stds.max():.4f} (should be ~1)")

# Save scaler
with open(OUT / "scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)
print("  ✓ Scaler saved")

# ── 2.4: Sequence Windowing ────────────────────────────────────────────────
print(f"\n[2.4] Creating sliding windows (window_size={WINDOW_SIZE})...")
print("  This builds sequences per patient with NO cross-patient contamination.")

def create_windows(df_in, feature_cols, target_col, window_size, split_mask):
    """
    Create sliding windows per patient.
    Each sample: X_seq shape (window_size, n_features), y scalar (target on last day).
    Also returns flat features (last day of window only).
    """
    X_seq_list = []
    X_flat_list = []
    y_list = []
    patient_list = []
    date_list = []

    # Only use rows in the split
    df_split = df_in[split_mask].copy()

    for pid in sorted(df_split['patient_id'].unique()):
        pdata = df_split[df_split['patient_id'] == pid].sort_values('date')
        features = pdata[feature_cols].values
        targets = pdata[target_col].values
        dates = pdata['date'].values

        if len(pdata) < window_size:
            continue

        for i in range(window_size - 1, len(pdata)):
            # Window: rows [i - window_size + 1, ..., i]
            window = features[i - window_size + 1: i + 1]   # shape: (window_size, n_features)
            flat = features[i]                                # shape: (n_features,) — last day
            target = targets[i]
            date = dates[i]

            X_seq_list.append(window)
            X_flat_list.append(flat)
            y_list.append(target)
            patient_list.append(pid)
            date_list.append(date)

    X_seq = np.array(X_seq_list, dtype=np.float32)
    X_flat = np.array(X_flat_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    patients = np.array(patient_list)
    dates = np.array(date_list)

    # Sort by date first, then patient — so model sees all patients' same-day data together
    sort_idx = np.lexsort((patients, dates))
    return X_seq[sort_idx], X_flat[sort_idx], y[sort_idx], patients[sort_idx], dates[sort_idx]


# For training data: we need to handle the boundary carefully.
# The first WINDOW_SIZE-1 rows of each patient in training can't form a full window.
# But we also must NOT let a training window bleed into val/test period,
# and a val window must NOT include test-period data.

# For val/test: we allow the lookback to reach into earlier periods
# (this is realistic — at inference time you'd have historical data).
# So we create windows using ALL data up to each split boundary.

# APPROACH: For each split, we include prior data for windowing context
# but only emit samples where the PREDICTION DATE falls in the split.

print("  Building training windows...")
# Train: only dates ≤ TRAIN_END
X_train_seq, X_train_flat, y_train, pat_train, date_train = create_windows(
    df_scaled, all_features, TARGET, WINDOW_SIZE, train_mask
)
print(f"    Train: {X_train_seq.shape[0]:,} samples, seq shape {X_train_seq.shape}")

# Validation: dates in val period, but allow lookback into train
print("  Building validation windows...")
# Include train + val data, emit only val-period predictions
val_context_mask = df_scaled['date'] <= VAL_END
X_val_all_seq, X_val_all_flat, y_val_all, pat_val_all, date_val_all = create_windows(
    df_scaled, all_features, TARGET, WINDOW_SIZE, val_context_mask
)
# Filter to only val-period predictions
val_date_mask = date_val_all > np.datetime64(TRAIN_END)
X_val_seq = X_val_all_seq[val_date_mask]
X_val_flat = X_val_all_flat[val_date_mask]
y_val = y_val_all[val_date_mask]
pat_val = pat_val_all[val_date_mask]
date_val = date_val_all[val_date_mask]
print(f"    Val:   {X_val_seq.shape[0]:,} samples, seq shape {X_val_seq.shape}")

# Test: dates in test period, allow lookback into train+val
print("  Building test windows...")
X_test_all_seq, X_test_all_flat, y_test_all, pat_test_all, date_test_all = create_windows(
    df_scaled, all_features, TARGET, WINDOW_SIZE, df_scaled.index >= 0  # all data
)
# Filter to only test-period predictions
test_date_mask = date_test_all > np.datetime64(VAL_END)
X_test_seq = X_test_all_seq[test_date_mask]
X_test_flat = X_test_all_flat[test_date_mask]
y_test = y_test_all[test_date_mask]
pat_test = pat_test_all[test_date_mask]
date_test = date_test_all[test_date_mask]
print(f"    Test:  {X_test_seq.shape[0]:,} samples, seq shape {X_test_seq.shape}")

# ── 2.5: Class Imbalance — Compute Weights ────────────────────────────────
print("\n[2.5] Computing class weights (NO SMOTE)...")

# sklearn class weights
cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train)
class_weights = {0: float(cw[0]), 1: float(cw[1])}
pos_weight = class_weights[1] / class_weights[0]  # for focal loss / BCE

print(f"  Class 0 (No VOC) weight: {class_weights[0]:.4f}")
print(f"  Class 1 (VOC) weight:    {class_weights[1]:.4f}")
print(f"  Positive weight ratio:   {pos_weight:.2f}x")

# Also compute for XGBoost's scale_pos_weight
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos
print(f"  scale_pos_weight (XGB):  {scale_pos_weight:.2f}")

# ── 2.6: Save Everything ──────────────────────────────────────────────────
print("\n[2.6] Saving prepared datasets...")

# Save flat data as CSV (readable)
for name, X, y, pat, dt in [
    ('train', X_train_flat, y_train, pat_train, date_train),
    ('val',   X_val_flat,   y_val,   pat_val,   date_val),
    ('test',  X_test_flat,  y_test,  pat_test,  date_test),
]:
    flat_df = pd.DataFrame(X, columns=all_features)
    flat_df.insert(0, 'patient_id', pat)
    flat_df.insert(1, 'date', pd.to_datetime(dt))
    flat_df['voc_today'] = y
    flat_df.to_csv(OUT / f"{name}_flat.csv", index=False)
    print(f"  ✓ {name}_flat.csv  ({len(flat_df):,} rows × {flat_df.shape[1]} cols)")

# Save labels + metadata as CSV
labels_df = pd.concat([
    pd.DataFrame({'split': 'train', 'patient_id': pat_train,
                  'date': pd.to_datetime(date_train), 'voc_today': y_train}),
    pd.DataFrame({'split': 'val', 'patient_id': pat_val,
                  'date': pd.to_datetime(date_val), 'voc_today': y_val}),
    pd.DataFrame({'split': 'test', 'patient_id': pat_test,
                  'date': pd.to_datetime(date_test), 'voc_today': y_test}),
], ignore_index=True)
labels_df.to_csv(OUT / "labels_all_splits.csv", index=False)
print(f"  ✓ labels_all_splits.csv  ({len(labels_df):,} rows)")

# Sequence data must stay as npy (3D arrays don't fit in CSV)
# But we keep them internal — the modeling scripts load them directly
for name, arr in [
    ('X_train_seq', X_train_seq), ('X_val_seq', X_val_seq), ('X_test_seq', X_test_seq),
]:
    np.save(OUT / f"{name}.npy", arr)
    print(f"  ✓ {name}.npy  {arr.shape}  (3D sequence — must be npy)")

# Feature names as CSV
feat_df = pd.DataFrame({
    'feature': all_features,
    'type': ['continuous' if f in continuous_features
             else 'binary' if f in BINARY_FEATURES
             else 'ordinal' for f in all_features]
})
feat_df.to_csv(OUT / "feature_names.csv", index=False)
print("  ✓ feature_names.csv")

# Class weights as CSV
cw_df = pd.DataFrame([{
    'class_0_weight': class_weights[0],
    'class_1_weight': class_weights[1],
    'pos_weight': pos_weight,
    'scale_pos_weight': scale_pos_weight,
    'n_train_pos': int(n_pos),
    'n_train_neg': int(n_neg),
    'train_voc_rate': float(y_train.mean()),
}])
cw_df.to_csv(OUT / "class_weights.csv", index=False)
print("  ✓ class_weights.csv")

# Split info as CSV
splits_rows = []
for split_name, y_arr, pat_arr, dt_arr in [
    ('train', y_train, pat_train, date_train),
    ('val', y_val, pat_val, date_val),
    ('test', y_test, pat_test, date_test),
]:
    splits_rows.append({
        'split': split_name,
        'n_samples': len(y_arr),
        'n_voc': int(y_arr.sum()),
        'voc_rate': float(y_arr.mean()),
        'date_min': str(dt_arr.min())[:10],
        'date_max': str(dt_arr.max())[:10],
        'n_patients': int(len(np.unique(pat_arr))),
    })
splits_df = pd.DataFrame(splits_rows)
splits_df.to_csv(OUT / "splits_info.csv", index=False)
print("  ✓ splits_info.csv")

# Keep scaler as pkl (it's a sklearn object, not tabular data)
with open(OUT / "scaler.pkl", 'wb') as f:
    pickle.dump(scaler, f)
print("  ✓ scaler.pkl")

# ── 2.7: Verification & Summary ───────────────────────────────────────────
print("\n" + "=" * 70)
print("PHASE 2 COMPLETE — DATA PREPARATION SUMMARY")
print("=" * 70)

print(f"""
Dataset Configuration:
  Window size:    {WINDOW_SIZE} days
  Features:       {len(all_features)} per time step
  Sequence shape: ({WINDOW_SIZE}, {len(all_features)})

Temporal Splits:
  ┌─────────┬──────────┬─────────┬──────────┬────────────────────────────┐
  │ Split   │ Samples  │ VOC     │ VOC Rate │ Date Range                 │
  ├─────────┼──────────┼─────────┼──────────┼────────────────────────────┤
  │ Train   │ {len(y_train):>8,} │ {int(y_train.sum()):>7,} │ {y_train.mean()*100:>6.2f}%  │ {str(date_train.min())[:10]} → {str(date_train.max())[:10]} │
  │ Val     │ {len(y_val):>8,} │ {int(y_val.sum()):>7,} │ {y_val.mean()*100:>6.2f}%  │ {str(date_val.min())[:10]} → {str(date_val.max())[:10]} │
  │ Test    │ {len(y_test):>8,} │ {int(y_test.sum()):>7,} │ {y_test.mean()*100:>6.2f}%  │ {str(date_test.min())[:10]} → {str(date_test.max())[:10]} │
  └─────────┴──────────┴─────────┴──────────┴────────────────────────────┘

Class Imbalance Strategy (NO SMOTE):
  Class weights:     {{0: {class_weights[0]:.4f}, 1: {class_weights[1]:.4f}}}
  Positive weight:   {pos_weight:.2f}x
  scale_pos_weight:  {scale_pos_weight:.2f} (for XGBoost)

Leakage Checks:
  ✓ Scaler fitted on training data ONLY
  ✓ Val/Test windows may look back into prior periods (realistic)
  ✓ No future data leaks into any split
  ✓ Windows respect patient boundaries (no cross-patient sequences)

Output saved to: {OUT.resolve()}
""")

# Quick sanity: verify no leakage
print("Running leakage verification...")
assert np.all(date_train <= np.datetime64(TRAIN_END)), "LEAK: train dates exceed boundary!"
assert np.all(date_val > np.datetime64(TRAIN_END)), "LEAK: val dates in train period!"
assert np.all(date_val <= np.datetime64(VAL_END)), "LEAK: val dates exceed boundary!"
assert np.all(date_test > np.datetime64(VAL_END)), "LEAK: test dates in val period!"
print("  ✓ All leakage checks passed!")
print("  ✓ Phase 2 complete — ready for modeling!")
