"""
Generate thesis-quality visualizations for Chapters 4–6.
Covers: EDA highlights, model results, threshold analysis, feature importance.
All figures sized for A4 document embedding.
"""

import sys, warnings, os
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'modeling'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import precision_recall_curve, roc_curve, confusion_matrix
import pickle

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "prepared_data"
RESULTS_DIR = ROOT / "modeling" / "results"
PLOTS_DIR = ROOT / "thesis_figures"
PLOTS_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 9, 'figure.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.dpi': 300,
})

# ── Load data ───────────────────────────────────────────────────────────────
test = pd.read_csv(DATA_DIR / "test_flat.csv")
y_test = test['voc_today'].values
df_metrics = pd.read_csv(RESULTS_DIR / "all_model_comparison.csv")

# Load all probabilities
prob_dict = {}
for pf in RESULTS_DIR.glob("*_probs_test.csv"):
    raw = pf.stem.replace("_probs_test", "")
    mf = RESULTS_DIR / f"{raw}_metrics.csv"
    if mf.exists():
        name = pd.read_csv(mf)['model'].iloc[0]
    else:
        name = raw.replace('_', ' ').title()
    prob_dict[name] = pd.read_csv(pf)['predicted_probability'].values

print(f"Loaded {len(prob_dict)} models, test set: {len(y_test)} samples ({y_test.sum()} VOC)")

# ── Color palette ───────────────────────────────────────────────────────────
model_order = df_metrics.sort_values('auc_pr', ascending=False)['model'].tolist()
palette = dict(zip(model_order, sns.color_palette('tab20', len(model_order))))

# Category assignments
categories = {
    'Logistic Regression': 'Classical ML',
    'Decision Tree': 'Classical ML',
    'Random Forest': 'Classical ML',
    'XGBoost': 'Gradient Boosting',
    'LightGBM': 'Gradient Boosting',
    'CatBoost': 'Gradient Boosting',
    'LSTM': 'Deep Learning',
    'BiLSTM': 'Deep Learning',
    'GRU': 'Deep Learning',
    'Temporal CNN': 'Deep Learning',
    'CNN-LSTM': 'Deep Learning',
    'Transformer': 'Deep Learning',
}
cat_colors = {'Classical ML': '#2196F3', 'Gradient Boosting': '#FF9800', 'Deep Learning': '#4CAF50'}


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 1: Model Performance Overview (Grouped Bar)
# ═════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
key_metrics = [('auc_pr', 'AUC-PR'), ('f1', 'F1 Score'),
               ('sensitivity', 'Sensitivity (Recall)'), ('auc_roc', 'AUC-ROC')]

for ax, (col, title) in zip(axes.flat, key_metrics):
    data = df_metrics.sort_values(col, ascending=True)
    colors = [cat_colors[categories[m]] for m in data['model']]
    ax.barh(data['model'], data[col], color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xlabel(title)
    ax.set_title(title)
    for i, v in enumerate(data[col]):
        ax.text(v + 0.0005, i, f'{v:.4f}', va='center', fontsize=8)

# Legend
from matplotlib.patches import Patch
handles = [Patch(facecolor=c, label=l) for l, c in cat_colors.items()]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=10,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle('Figure 4.1: Comparative Model Performance Across Key Metrics', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_1_model_performance_overview.png")
plt.close()
print("✓ fig4_1_model_performance_overview.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 2: PR Curves (All Models, Publication Quality)
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 8))
for name in model_order:
    prec, rec, _ = precision_recall_curve(y_test, prob_dict[name])
    auc_pr = df_metrics[df_metrics['model'] == name]['auc_pr'].values[0]
    ax.plot(rec, prec, label=f'{name} (AP={auc_pr:.4f})', color=palette[name], linewidth=1.5)

baseline = y_test.mean()
ax.axhline(y=baseline, color='grey', linestyle='--', linewidth=1, label=f'Random (P={baseline:.4f})')
ax.set_xlabel('Recall (Sensitivity)')
ax.set_ylabel('Precision')
ax.set_title('Figure 4.2: Precision-Recall Curves for All Models')
ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
ax.set_xlim([0, 1])
ax.set_ylim([0, max(0.08, baseline * 5)])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_2_pr_curves.png")
plt.close()
print("✓ fig4_2_pr_curves.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 3: ROC Curves (All Models)
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 8))
for name in model_order:
    fpr, tpr, _ = roc_curve(y_test, prob_dict[name])
    auc_roc = df_metrics[df_metrics['model'] == name]['auc_roc'].values[0]
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc_roc:.4f})', color=palette[name], linewidth=1.5)

ax.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1, label='Random (AUC=0.5)')
ax.set_xlabel('False Positive Rate (1 - Specificity)')
ax.set_ylabel('True Positive Rate (Sensitivity)')
ax.set_title('Figure 4.3: Receiver Operating Characteristic (ROC) Curves')
ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_3_roc_curves.png")
plt.close()
print("✓ fig4_3_roc_curves.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 4: Confusion Matrix Grid (Top 6 Models)
# ═════════════════════════════════════════════════════════════════════════════
top6 = df_metrics.sort_values('auc_pr', ascending=False).head(6)
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (_, row) in zip(axes.flat, top6.iterrows()):
    cm = np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]]).astype(int)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Pred Neg', 'Pred Pos'],
                yticklabels=['Actual Neg', 'Actual Pos'],
                annot_kws={'size': 12})
    ax.set_title(f"{row['model']}\nF1={row['f1']:.4f}, Sens={row['sensitivity']:.4f}", fontsize=10)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

fig.suptitle('Figure 4.4: Confusion Matrices for Top 6 Models (by AUC-PR)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_4_confusion_matrices_top6.png")
plt.close()
print("✓ fig4_4_confusion_matrices_top6.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 5: Performance Heatmap (All Models × All Metrics)
# ═════════════════════════════════════════════════════════════════════════════
heat_cols = ['auc_roc', 'auc_pr', 'f1', 'sensitivity', 'specificity', 'precision', 'brier', 'log_loss']
heat_labels = ['AUC-ROC', 'AUC-PR', 'F1', 'Sensitivity', 'Specificity', 'Precision', 'Brier↓', 'Log Loss↓']
heat_data = df_metrics.set_index('model')[heat_cols].copy()
heat_data.columns = heat_labels

fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(heat_data, annot=True, fmt='.4f', cmap='YlOrRd', ax=ax,
            linewidths=0.5, annot_kws={'size': 9})
ax.set_title('Figure 4.5: Performance Heatmap Across All Models and Metrics', fontsize=14)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_5_performance_heatmap.png")
plt.close()
print("✓ fig4_5_performance_heatmap.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 6: Model Category Comparison (Box/Violin)
# ═════════════════════════════════════════════════════════════════════════════
df_cat = df_metrics.copy()
df_cat['category'] = df_cat['model'].map(categories)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (col, title) in zip(axes, [('auc_pr', 'AUC-PR'), ('f1', 'F1 Score'), ('sensitivity', 'Sensitivity')]):
    order = ['Classical ML', 'Gradient Boosting', 'Deep Learning']
    colors = [cat_colors[c] for c in order]
    parts = ax.boxplot(
        [df_cat[df_cat['category'] == c][col].values for c in order],
        labels=order, patch_artist=True, widths=0.6
    )
    for patch, color in zip(parts['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    # overlay points
    for i, c in enumerate(order):
        vals = df_cat[df_cat['category'] == c][col].values
        ax.scatter([i + 1] * len(vals), vals, color='black', s=30, zorder=5, alpha=0.7)
        for j, (v, m) in enumerate(zip(vals, df_cat[df_cat['category'] == c]['model'])):
            ax.annotate(m, (i + 1, v), fontsize=6, ha='left', xytext=(5, 0),
                       textcoords='offset points')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('Figure 4.6: Performance Distribution by Model Category', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_6_category_comparison.png")
plt.close()
print("✓ fig4_6_category_comparison.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 7: Threshold Sensitivity Analysis
# ═════════════════════════════════════════════════════════════════════════════
sweep = pd.read_csv(RESULTS_DIR / "threshold_sweep.csv")
# Pick top 4 models + show how they degrade
top4_names = ['CNN-LSTM', 'XGBoost', 'CatBoost', 'LSTM']
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (col, title) in zip(axes, [('f1', 'F1 Score'), ('sensitivity', 'Sensitivity'), ('specificity', 'Specificity')]):
    for name in top4_names:
        sub = sweep[sweep['model'] == name].sort_values('threshold')
        ax.plot(sub['threshold'], sub[col], 'o-', label=name, linewidth=2, markersize=6)
    ax.set_xlabel('Classification Threshold')
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

fig.suptitle('Figure 4.7: Effect of Threshold Reduction on Model Performance', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_7_threshold_sensitivity.png")
plt.close()
print("✓ fig4_7_threshold_sensitivity.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 8: Predicted Probability Distributions (VOC vs Non-VOC)
# ═════════════════════════════════════════════════════════════════════════════
top4_probs = {n: prob_dict[n] for n in top4_names}
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (name, probs) in zip(axes.flat, top4_probs.items()):
    voc_probs = probs[y_test == 1]
    novoc_probs = probs[y_test == 0]
    ax.hist(novoc_probs, bins=80, alpha=0.6, label=f'Non-VOC (n={len(novoc_probs):,})',
            color='steelblue', density=True)
    ax.hist(voc_probs, bins=80, alpha=0.7, label=f'VOC (n={len(voc_probs)})',
            color='red', density=True)
    thresh = df_metrics[df_metrics['model'] == name]['threshold'].values[0]
    ax.axvline(x=thresh, color='black', linestyle='--', linewidth=1.5, label=f'Threshold={thresh:.3f}')
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Density')
    ax.set_title(name)
    ax.legend(fontsize=8)
    ax.set_xlim([0, 1])

fig.suptitle('Figure 4.8: Predicted Probability Distributions (VOC vs Non-VOC)', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_8_probability_distributions.png")
plt.close()
print("✓ fig4_8_probability_distributions.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 9: Sensitivity vs Specificity Trade-off
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 7))
for _, row in df_metrics.iterrows():
    color = cat_colors[categories[row['model']]]
    ax.scatter(row['specificity'], row['sensitivity'], s=120, color=color,
               edgecolors='black', linewidth=0.5, zorder=5)
    ax.annotate(row['model'], (row['specificity'], row['sensitivity']),
                fontsize=8, ha='left', xytext=(5, 5), textcoords='offset points')

# Quadrant lines
ax.axhline(y=0.15, color='grey', linestyle=':', alpha=0.5)
ax.axvline(x=0.90, color='grey', linestyle=':', alpha=0.5)
ax.set_xlabel('Specificity')
ax.set_ylabel('Sensitivity')
ax.set_title('Figure 4.9: Sensitivity-Specificity Trade-off by Model')
handles = [Patch(facecolor=c, label=l, edgecolor='black') for l, c in cat_colors.items()]
ax.legend(handles=handles, loc='upper right')
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_9_sens_spec_tradeoff.png")
plt.close()
print("✓ fig4_9_sens_spec_tradeoff.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 10: Feature Importance (XGBoost)
# ═════════════════════════════════════════════════════════════════════════════
try:
    with open(RESULTS_DIR / "xgboost_model.pkl", 'rb') as f:
        xgb_model = pickle.load(f)
    feat_names = pd.read_csv(DATA_DIR / "feature_names.csv")['feature'].tolist()
    importances = xgb_model.feature_importances_
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(sorted_idx)), importances[sorted_idx], color='steelblue')
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feat_names[i] for i in sorted_idx])
    ax.set_xlabel('Feature Importance (Gain)')
    ax.set_title('Figure 4.10: XGBoost Feature Importance')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_10_xgboost_feature_importance.png")
    plt.close()
    print("✓ fig4_10_xgboost_feature_importance.png")
except Exception as e:
    print(f"⚠ Could not generate feature importance: {e}")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 11: Feature Importance (LightGBM)
# ═════════════════════════════════════════════════════════════════════════════
try:
    with open(RESULTS_DIR / "lightgbm_model.pkl", 'rb') as f:
        lgbm_model = pickle.load(f)
    feat_names = pd.read_csv(DATA_DIR / "feature_names.csv")['feature'].tolist()
    importances = lgbm_model.feature_importances_
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(sorted_idx)), importances[sorted_idx], color='#FF9800')
    ax.set_yticks(range(len(sorted_idx)))
    ax.set_yticklabels([feat_names[i] for i in sorted_idx])
    ax.set_xlabel('Feature Importance (Split Count)')
    ax.set_title('Figure 4.11: LightGBM Feature Importance')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fig4_11_lightgbm_feature_importance.png")
    plt.close()
    print("✓ fig4_11_lightgbm_feature_importance.png")
except Exception as e:
    print(f"⚠ Could not generate LightGBM importance: {e}")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 12: Training Timeline Summary
# ═════════════════════════════════════════════════════════════════════════════
splits = pd.read_csv(DATA_DIR / "splits_info.csv")
fig, ax = plt.subplots(figsize=(12, 3))
colors_split = ['#2196F3', '#FF9800', '#F44336']
for i, (_, row) in enumerate(splits.iterrows()):
    start = pd.to_datetime(row['date_min'])
    end = pd.to_datetime(row['date_max'])
    ax.barh(0, (end - start).days, left=(start - pd.to_datetime('2018-01-01')).days,
            height=0.5, color=colors_split[i], edgecolor='black', linewidth=0.5,
            label=f"{row['split'].title()}: {row['date_min']} → {row['date_max']} "
                  f"(n={row['n_samples']:,}, VOC={row['n_voc']}, rate={row['voc_rate']:.2%})")
ax.set_yticks([])
ax.set_xlabel('Days since 2018-01-01')
ax.set_title('Figure 4.12: Temporal Data Split for Training, Validation, and Testing')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), fontsize=9, ncol=1)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_12_data_split_timeline.png")
plt.close()
print("✓ fig4_12_data_split_timeline.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 13: Class Distribution Pie
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 6))
voc_count = int(y_test.sum())
novoc_count = len(y_test) - voc_count
ax.pie([novoc_count, voc_count],
       labels=[f'Non-VOC\n(n={novoc_count:,}, {novoc_count/len(y_test):.1%})',
               f'VOC\n(n={voc_count}, {voc_count/len(y_test):.1%})'],
       colors=['#2196F3', '#F44336'], autopct='%1.2f%%', startangle=90,
       textprops={'fontsize': 10}, explode=(0, 0.1))
ax.set_title('Figure 4.13: Test Set Class Distribution')
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_13_class_distribution.png")
plt.close()
print("✓ fig4_13_class_distribution.png")


# ═════════════════════════════════════════════════════════════════════════════
#  FIGURE 14: Ranked Model Comparison (Lollipop)
# ═════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 7))
ranked = df_metrics.sort_values('auc_pr', ascending=True)
y_pos = range(len(ranked))
colors = [cat_colors[categories[m]] for m in ranked['model']]

ax.hlines(y_pos, 0, ranked['auc_pr'], color=colors, linewidth=2)
ax.scatter(ranked['auc_pr'], y_pos, color=colors, s=100, zorder=5, edgecolors='black')
ax.set_yticks(y_pos)
ax.set_yticklabels(ranked['model'])
ax.set_xlabel('AUC-PR')
ax.set_title('Figure 4.14: Model Ranking by AUC-PR (Primary Metric)')
handles = [Patch(facecolor=c, label=l, edgecolor='black') for l, c in cat_colors.items()]
ax.legend(handles=handles, loc='lower right')
ax.grid(True, alpha=0.3, axis='x')

baseline = y_test.mean()
ax.axvline(x=baseline, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Random baseline')
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_14_model_ranking_lollipop.png")
plt.close()
print("✓ fig4_14_model_ranking_lollipop.png")


print(f"\n✓ All {14} thesis figures saved to: {PLOTS_DIR}")
print("Done ✓")
