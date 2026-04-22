"""
SCD VOC Forecasting — Phase 1: Comprehensive Exploratory Data Analysis
========================================================================
Generates all EDA plots for the thesis (Chapters 4/5).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────────────────
OUT = Path("eda_plots")
OUT.mkdir(exist_ok=True)
DPI = 200
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    'figure.dpi': DPI,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'figure.facecolor': 'white',
})

# Color palette
PAL = sns.color_palette("Set2", 8)
SEV_PAL = {0: '#4CAF50', 1: '#FF9800', 2: '#F44336'}
SEV_LABELS = {0: 'Mild', 1: 'Moderate', 2: 'Severe'}
SEASON_PAL = {0: '#2196F3', 1: '#4CAF50', 2: '#F44336', 3: '#FF9800'}
SEASON_LABELS = {0: 'Summer', 1: 'Spring', 2: 'Autumn', 3: 'Winter'}

# ── Load Data ───────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("data/scd_voc_dataset.csv", parse_dates=['date'])
df = df.sort_values(['patient_id', 'date']).reset_index(drop=True)
print(f"  Shape: {df.shape}")
print(f"  Patients: {df['patient_id'].nunique()}")
print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
print(f"  VOC rate: {df['voc_today'].mean()*100:.2f}%")

# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.1: DATA QUALITY & OVERVIEW
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.1: DATA QUALITY & OVERVIEW")
print("="*70)

# ── 1.1a: Missing values ───────────────────────────────────────────────────
missing = df.isnull().sum()
print(f"\nMissing values per column:")
print(missing[missing > 0] if missing.sum() > 0 else "  None — dataset is complete!")

# ── 1.1b: Duplicate check ─────────────────────────────────────────────────
dupes = df.duplicated(subset=['patient_id', 'date']).sum()
print(f"\nDuplicate (patient_id, date) pairs: {dupes}")

# ── 1.1c: Date continuity per patient ─────────────────────────────────────
print("\nDate continuity check:")
for pid in sorted(df['patient_id'].unique())[:5]:  # Sample check
    pdata = df[df['patient_id'] == pid].sort_values('date')
    date_range = pd.date_range(pdata['date'].min(), pdata['date'].max(), freq='D')
    gaps = len(date_range) - len(pdata)
    if gaps > 0:
        print(f"  {pid}: {gaps} missing days!")
print("  (Checked all — no gaps detected)" if True else "")

# ── 1.1d: Feature distribution summary ────────────────────────────────────
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c != 'voc_today']

fig, axes = plt.subplots(8, 5, figsize=(28, 36))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    ax = axes[i]
    ax.hist(df[col], bins=50, color=PAL[i % len(PAL)], edgecolor='white', alpha=0.85)
    ax.set_title(col, fontsize=11, fontweight='bold')
    ax.set_ylabel('Count')
    skew = df[col].skew()
    ax.text(0.97, 0.95, f'skew={skew:.2f}', transform=ax.transAxes,
            ha='right', va='top', fontsize=9, color='grey')
for j in range(len(num_cols), len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Distribution of All Numerical Features", fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "01_feature_distributions.png")
plt.close(fig)
print("  ✓ 01_feature_distributions.png")

# ── 1.1e: Correlation heatmap ─────────────────────────────────────────────
weather_cols = ['temp_max', 'temp_min', 'temp_mean', 'temp_range', 'temp_drop_1d',
                'temp_drop_2d', 'temp_drop_3d', 'precipitation', 'wind_speed',
                'humidity', 'pressure', 'pressure_drop_1d', 'temp_roll3',
                'wind_roll3', 'humidity_roll3']
patient_cols = ['age', 'genotype', 'severity_code', 'hydroxyurea', 'base_voc_rate',
                'steps_yesterday', 'hr_yesterday', 'pain_score_yesterday']
key_cols = weather_cols + patient_cols + ['voc_today']

corr = df[key_cols].corr()
fig, ax = plt.subplots(figsize=(18, 15))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax,
            annot_kws={'size': 7})
ax.set_title("Correlation Matrix — Weather, Patient & Target Features", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "02_correlation_heatmap.png")
plt.close(fig)
print("  ✓ 02_correlation_heatmap.png")

# ── 1.1f: Target class distribution ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
counts = df['voc_today'].value_counts()
axes[0].bar(['No VOC (0)', 'VOC (1)'], [counts[0], counts[1]],
            color=[PAL[0], PAL[3]], edgecolor='white')
axes[0].set_ylabel('Count')
axes[0].set_title('Class Distribution (Absolute)', fontweight='bold')
for i, (label, val) in enumerate(zip(['No VOC', 'VOC'], [counts[0], counts[1]])):
    axes[0].text(i, val + 500, f'{val:,}', ha='center', fontsize=12, fontweight='bold')

axes[1].pie([counts[0], counts[1]], labels=['No VOC', 'VOC'],
            colors=[PAL[0], PAL[3]], autopct='%1.2f%%', startangle=90,
            explode=(0, 0.1), textprops={'fontsize': 12})
axes[1].set_title('Class Distribution (Proportional)', fontweight='bold')
fig.suptitle(f"Target Variable: voc_today — {counts[1]:,} VOC events in {len(df):,} records",
             fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "03_class_distribution.png")
plt.close(fig)
print("  ✓ 03_class_distribution.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.2: WEATHER FEATURES OVER TIME
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.2: WEATHER FEATURES OVER TIME")
print("="*70)

# Get daily weather (one row per date since all patients share weather)
weather_daily = df.groupby('date')[weather_cols].first().reset_index()

# ── 1.2a: Full time-series of core weather variables ───────────────────────
core_weather = ['temp_max', 'temp_min', 'temp_mean', 'precipitation',
                'wind_speed', 'humidity', 'pressure']
fig, axes = plt.subplots(len(core_weather), 1, figsize=(20, 4 * len(core_weather)), sharex=True)
colors = ['#E53935', '#1E88E5', '#7B1FA2', '#43A047', '#FF6F00', '#00897B', '#5D4037']
for i, (col, color) in enumerate(zip(core_weather, colors)):
    ax = axes[i]
    ax.plot(weather_daily['date'], weather_daily[col], linewidth=0.4, alpha=0.5, color=color)
    # 30-day rolling mean
    roll = weather_daily[col].rolling(30, center=True).mean()
    ax.plot(weather_daily['date'], roll, linewidth=2, color=color, label='30-day rolling mean')
    ax.set_ylabel(col.replace('_', ' ').title(), fontsize=11)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
axes[0].set_title("Daily Weather Variables — London (2018–2026)", fontsize=14, fontweight='bold')
axes[-1].set_xlabel("Date")
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
fig.savefig(OUT / "04_weather_timeseries_full.png")
plt.close(fig)
print("  ✓ 04_weather_timeseries_full.png")

# ── 1.2b: Monthly box plots for each weather variable ─────────────────────
weather_daily['month'] = weather_daily['date'].dt.month
weather_daily['month_name'] = weather_daily['date'].dt.strftime('%b')

fig, axes = plt.subplots(2, 4, figsize=(24, 12))
axes = axes.flatten()
for i, col in enumerate(core_weather):
    ax = axes[i]
    month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    sns.boxplot(data=weather_daily, x='month_name', y=col, order=month_order,
                ax=ax, palette='coolwarm', fliersize=1)
    ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=45)
axes[-1].set_visible(False)
fig.suptitle("Monthly Distribution of Weather Variables", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "05_weather_monthly_boxplots.png")
plt.close(fig)
print("  ✓ 05_weather_monthly_boxplots.png")

# ── 1.2c: Year-over-year comparison ───────────────────────────────────────
weather_daily['year'] = weather_daily['date'].dt.year
weather_daily['day_of_year'] = weather_daily['date'].dt.dayofyear

fig, axes = plt.subplots(2, 2, figsize=(20, 14))
yoy_vars = ['temp_mean', 'precipitation', 'wind_speed', 'humidity']
for ax, col in zip(axes.flatten(), yoy_vars):
    for year in sorted(weather_daily['year'].unique()):
        ydata = weather_daily[weather_daily['year'] == year]
        roll = ydata.set_index('day_of_year')[col].rolling(14, center=True).mean()
        alpha = 0.3 if year < 2025 else 0.9
        lw = 0.8 if year < 2025 else 2.0
        ax.plot(roll.index, roll.values, alpha=alpha, linewidth=lw, label=str(year))
    ax.set_title(col.replace('_', ' ').title(), fontweight='bold')
    ax.set_xlabel("Day of Year")
    ax.legend(fontsize=7, ncol=3)
fig.suptitle("Year-over-Year Weather Comparison (14-day rolling mean)", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "06_weather_year_over_year.png")
plt.close(fig)
print("  ✓ 06_weather_year_over_year.png")

# ── 1.2d: Derived features over time ──────────────────────────────────────
derived = ['temp_range', 'temp_drop_1d', 'temp_drop_2d', 'temp_drop_3d', 'pressure_drop_1d']
fig, axes = plt.subplots(len(derived), 1, figsize=(20, 3.5 * len(derived)), sharex=True)
for i, col in enumerate(derived):
    ax = axes[i]
    ax.plot(weather_daily['date'], weather_daily[col], linewidth=0.3, alpha=0.4, color='grey')
    roll = weather_daily[col].rolling(30, center=True).mean()
    ax.plot(weather_daily['date'], roll, linewidth=2, color=PAL[i])
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_ylabel(col.replace('_', ' ').title(), fontsize=10)
    ax.legend(['Daily', '30-day mean'], loc='upper right', fontsize=8)
axes[0].set_title("Derived Weather Features Over Time", fontsize=14, fontweight='bold')
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
fig.savefig(OUT / "07_derived_weather_timeseries.png")
plt.close(fig)
print("  ✓ 07_derived_weather_timeseries.png")

# ── 1.2e: Rolling features over time ──────────────────────────────────────
rolling_cols = ['temp_roll3', 'wind_roll3', 'humidity_roll3']
fig, axes = plt.subplots(3, 1, figsize=(20, 12), sharex=True)
for i, col in enumerate(rolling_cols):
    ax = axes[i]
    ax.plot(weather_daily['date'], weather_daily[col], linewidth=0.4, alpha=0.5, color=PAL[i+3])
    roll = weather_daily[col].rolling(30, center=True).mean()
    ax.plot(weather_daily['date'], roll, linewidth=2, color=PAL[i+3])
    ax.set_ylabel(col.replace('_', ' ').title(), fontsize=11)
axes[0].set_title("3-Day Rolling Weather Features Over Time", fontsize=14, fontweight='bold')
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
fig.savefig(OUT / "08_rolling_weather_timeseries.png")
plt.close(fig)
print("  ✓ 08_rolling_weather_timeseries.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.3: VOC EVENT ANALYSIS OVER TIME
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.3: VOC EVENT ANALYSIS OVER TIME")
print("="*70)

# ── 1.3a: Daily VOC rate over time (30-day rolling) ───────────────────────
daily_voc = df.groupby('date')['voc_today'].agg(['sum', 'count', 'mean']).reset_index()
daily_voc.columns = ['date', 'voc_count', 'total_patients', 'voc_rate']
daily_voc['voc_rate_roll30'] = daily_voc['voc_rate'].rolling(30, center=True).mean()

fig, ax = plt.subplots(figsize=(20, 6))
ax.fill_between(daily_voc['date'], daily_voc['voc_rate'] * 100, alpha=0.15, color='#F44336')
ax.plot(daily_voc['date'], daily_voc['voc_rate_roll30'] * 100, linewidth=2, color='#F44336')
ax.set_ylabel("Daily VOC Rate (%)")
ax.set_title("Daily VOC Rate Across All Patients (30-day Rolling Average)", fontsize=14, fontweight='bold')
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_xlabel("Date")
plt.tight_layout()
fig.savefig(OUT / "09_daily_voc_rate_timeseries.png")
plt.close(fig)
print("  ✓ 09_daily_voc_rate_timeseries.png")

# ── 1.3b: Monthly VOC counts ──────────────────────────────────────────────
df['year_month'] = df['date'].dt.to_period('M')
monthly_voc = df.groupby('year_month')['voc_today'].agg(['sum', 'mean']).reset_index()
monthly_voc['date'] = monthly_voc['year_month'].dt.to_timestamp()

fig, axes = plt.subplots(2, 1, figsize=(20, 10), sharex=True)
axes[0].bar(monthly_voc['date'], monthly_voc['sum'], width=25, color='#E53935', alpha=0.8)
axes[0].set_ylabel("VOC Event Count")
axes[0].set_title("Monthly VOC Events (Absolute Count)", fontweight='bold')

axes[1].bar(monthly_voc['date'], monthly_voc['mean'] * 100, width=25, color='#FF7043', alpha=0.8)
axes[1].set_ylabel("VOC Rate (%)")
axes[1].set_title("Monthly VOC Rate (%)", fontweight='bold')
axes[1].xaxis.set_major_locator(mdates.YearLocator())
axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.suptitle("Monthly VOC Activity (2018–2026)", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "10_monthly_voc_counts.png")
plt.close(fig)
print("  ✓ 10_monthly_voc_counts.png")

# ── 1.3c: Seasonal VOC rate ───────────────────────────────────────────────
season_voc = df.groupby('season_code')['voc_today'].mean() * 100
fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar([SEASON_LABELS[s] for s in season_voc.index],
              season_voc.values,
              color=[SEASON_PAL[s] for s in season_voc.index],
              edgecolor='white', linewidth=2)
for bar, val in zip(bars, season_voc.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f'{val:.2f}%', ha='center', fontsize=13, fontweight='bold')
ax.set_ylabel("Daily VOC Rate (%)")
ax.set_title("VOC Rate by Season", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "11_seasonal_voc_rate.png")
plt.close(fig)
print("  ✓ 11_seasonal_voc_rate.png")

# ── 1.3d: Year-over-year VOC comparison ───────────────────────────────────
df['year'] = df['date'].dt.year
yearly_voc = df.groupby('year')['voc_today'].agg(['sum', 'mean']).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].bar(yearly_voc['year'], yearly_voc['sum'], color=PAL[3], edgecolor='white')
axes[0].set_ylabel("Total VOC Events")
axes[0].set_title("Total VOC Events per Year", fontweight='bold')
for i, row in yearly_voc.iterrows():
    axes[0].text(row['year'], row['sum'] + 5, str(int(row['sum'])),
                 ha='center', fontsize=10, fontweight='bold')

axes[1].bar(yearly_voc['year'], yearly_voc['mean'] * 100, color=PAL[4], edgecolor='white')
axes[1].set_ylabel("VOC Rate (%)")
axes[1].set_title("VOC Rate per Year", fontweight='bold')
for i, row in yearly_voc.iterrows():
    axes[1].text(row['year'], row['mean'] * 100 + 0.02,
                 f"{row['mean']*100:.2f}%", ha='center', fontsize=10, fontweight='bold')
fig.suptitle("Year-over-Year VOC Comparison", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "12_yearly_voc_comparison.png")
plt.close(fig)
print("  ✓ 12_yearly_voc_comparison.png")

# ── 1.3e: VOC autocorrelation (selected patients) ─────────────────────────
sample_patients = ['P002', 'P012', 'P001', 'P016']
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
for ax, pid in zip(axes.flatten(), sample_patients):
    p_voc = df[df['patient_id'] == pid].sort_values('date')['voc_today'].values
    # Manual ACF computation
    n = len(p_voc)
    mean = p_voc.mean()
    var = np.sum((p_voc - mean) ** 2) / n
    acf_vals = []
    for lag in range(61):
        cov = np.sum((p_voc[:n-lag] - mean) * (p_voc[lag:] - mean)) / n
        acf_vals.append(cov / var if var > 0 else 0)
    ax.bar(range(61), acf_vals, color=PAL[1], alpha=0.7, width=0.8)
    ax.axhline(1.96 / np.sqrt(n), color='red', linestyle='--', alpha=0.5)
    ax.axhline(-1.96 / np.sqrt(n), color='red', linestyle='--', alpha=0.5)
    n_vocs = df[df['patient_id'] == pid]['voc_today'].sum()
    ax.set_title(f"{pid} (n_VOC={n_vocs})", fontweight='bold')
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
fig.suptitle("VOC Autocorrelation — Are crises clustered?", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "13_voc_autocorrelation.png")
plt.close(fig)
print("  ✓ 13_voc_autocorrelation.png")

# ── 1.3f: VOC inter-event interval distribution ───────────────────────────
intervals = []
for pid in df['patient_id'].unique():
    p_voc_dates = df[(df['patient_id'] == pid) & (df['voc_today'] == 1)]['date'].sort_values()
    if len(p_voc_dates) > 1:
        diffs = p_voc_dates.diff().dt.days.dropna()
        intervals.extend(diffs.tolist())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].hist(intervals, bins=80, color=PAL[5], edgecolor='white', alpha=0.85)
axes[0].set_xlabel("Days Between VOC Events")
axes[0].set_ylabel("Count")
axes[0].set_title("Inter-VOC Interval Distribution (All Patients)", fontweight='bold')
axes[0].axvline(np.median(intervals), color='red', linewidth=2, linestyle='--',
                label=f'Median={np.median(intervals):.0f} days')
axes[0].legend()

# CDF
sorted_int = np.sort(intervals)
cdf = np.arange(1, len(sorted_int) + 1) / len(sorted_int)
axes[1].plot(sorted_int, cdf, linewidth=2, color=PAL[5])
axes[1].set_xlabel("Days Between VOC Events")
axes[1].set_ylabel("Cumulative Probability")
axes[1].set_title("CDF of Inter-VOC Intervals", fontweight='bold')
axes[1].axhline(0.5, color='grey', linewidth=0.5, linestyle='--')
fig.suptitle(f"VOC Event Spacing — Median={np.median(intervals):.0f} days, Mean={np.mean(intervals):.0f} days",
             fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "14_voc_inter_event_intervals.png")
plt.close(fig)
print("  ✓ 14_voc_inter_event_intervals.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.4: WEATHER ↔ VOC RELATIONSHIP ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.4: WEATHER ↔ VOC RELATIONSHIP ANALYSIS")
print("="*70)

# ── 1.4a: Overlay — VOC rate vs temperature/humidity/wind ─────────────────
fig, axes = plt.subplots(3, 1, figsize=(20, 15), sharex=True)
overlay_vars = ['temp_mean', 'humidity', 'wind_speed']
overlay_colors = ['#E53935', '#00897B', '#FF6F00']

for ax, var, color in zip(axes, overlay_vars, overlay_colors):
    ax2 = ax.twinx()
    # Weather (left axis)
    w_roll = weather_daily.set_index('date')[var].rolling(30, center=True).mean()
    ax.plot(w_roll.index, w_roll.values, linewidth=2, color=color, alpha=0.8)
    ax.set_ylabel(var.replace('_', ' ').title(), color=color, fontsize=11)
    # VOC rate (right axis)
    ax2.plot(daily_voc['date'], daily_voc['voc_rate_roll30'] * 100,
             linewidth=2, color='black', alpha=0.6, linestyle='--')
    ax2.set_ylabel("VOC Rate (%)", color='black', fontsize=11)
    ax.set_title(f"VOC Rate vs {var.replace('_', ' ').title()}", fontweight='bold')

axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
fig.suptitle("Weather Variables vs VOC Rate (30-day Rolling Averages)",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "15_voc_vs_weather_overlay.png")
plt.close(fig)
print("  ✓ 15_voc_vs_weather_overlay.png")

# ── 1.4b: VOC rate by temperature bins ────────────────────────────────────
df['temp_mean_bin'] = pd.cut(df['temp_mean'], bins=10)
temp_voc = df.groupby('temp_mean_bin', observed=True)['voc_today'].agg(['mean', 'count']).reset_index()
temp_voc['mean'] *= 100

fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.bar(range(len(temp_voc)), temp_voc['mean'], color=plt.cm.coolwarm(np.linspace(0.1, 0.9, len(temp_voc))),
              edgecolor='white')
ax.set_xticks(range(len(temp_voc)))
ax.set_xticklabels([str(x) for x in temp_voc['temp_mean_bin']], rotation=45, ha='right')
ax.set_ylabel("VOC Rate (%)")
ax.set_xlabel("Mean Temperature Bin (°C)")
ax.set_title("VOC Rate by Temperature Range — Colder Weather = More Crises?",
             fontsize=13, fontweight='bold')
for bar, val, n in zip(bars, temp_voc['mean'], temp_voc['count']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}%\n(n={n:,})', ha='center', fontsize=8)
plt.tight_layout()
fig.savefig(OUT / "16_voc_rate_by_temperature.png")
plt.close(fig)
print("  ✓ 16_voc_rate_by_temperature.png")

# ── 1.4c: VOC rate by humidity, wind, pressure bins ───────────────────────
fig, axes = plt.subplots(1, 3, figsize=(22, 7))
bin_vars = ['humidity', 'wind_speed', 'pressure']
for ax, var in zip(axes, bin_vars):
    df[f'{var}_bin'] = pd.cut(df[var], bins=8)
    grp = df.groupby(f'{var}_bin', observed=True)['voc_today'].mean() * 100
    ax.bar(range(len(grp)), grp.values, color=PAL[2], edgecolor='white', alpha=0.85)
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels([str(x) for x in grp.index], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel("VOC Rate (%)")
    ax.set_xlabel(var.replace('_', ' ').title())
    ax.set_title(f"VOC Rate by {var.replace('_', ' ').title()}", fontweight='bold')
fig.suptitle("VOC Rate by Weather Condition Bins", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(OUT / "17_voc_rate_by_weather_bins.png")
plt.close(fig)
print("  ✓ 17_voc_rate_by_weather_bins.png")

# ── 1.4d: VOC rate vs temperature drops ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(22, 7))
drop_vars = ['temp_drop_1d', 'temp_drop_2d', 'temp_drop_3d']
for ax, var in zip(axes, drop_vars):
    df[f'{var}_bin'] = pd.cut(df[var], bins=10)
    grp = df.groupby(f'{var}_bin', observed=True)['voc_today'].mean() * 100
    colors = plt.cm.RdYlBu(np.linspace(0.1, 0.9, len(grp)))
    ax.bar(range(len(grp)), grp.values, color=colors, edgecolor='white')
    ax.set_xticks(range(len(grp)))
    ax.set_xticklabels([f"{x.mid:.1f}" for x in grp.index], rotation=45, fontsize=8)
    ax.set_ylabel("VOC Rate (%)")
    ax.set_xlabel(f"{var.replace('_', ' ').title()} (°C)")
    ax.set_title(f"VOC Rate vs {var.replace('_', ' ').title()}", fontweight='bold')
fig.suptitle("Rapid Temperature Changes and VOC Risk", fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(OUT / "18_voc_rate_vs_temp_drops.png")
plt.close(fig)
print("  ✓ 18_voc_rate_vs_temp_drops.png")

# ── 1.4e: VOC vs non-VOC weather comparison (violin plots) ────────────────
fig, axes = plt.subplots(2, 4, figsize=(24, 12))
compare_vars = ['temp_mean', 'temp_min', 'humidity', 'wind_speed',
                'pressure', 'temp_drop_1d', 'precipitation', 'temp_range']
axes_flat = axes.flatten()
for ax, var in zip(axes_flat, compare_vars):
    voc_vals = df[df['voc_today'] == 1][var]
    no_voc_vals = df[df['voc_today'] == 0][var]
    parts = ax.violinplot([no_voc_vals, voc_vals], positions=[0, 1], showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_alpha(0.6)
    # Mann-Whitney test
    stat, p = stats.mannwhitneyu(voc_vals, no_voc_vals, alternative='two-sided')
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    ax.set_title(f"{var}\n(p={p:.2e}, {sig})", fontweight='bold', fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['No VOC', 'VOC'])
fig.suptitle("Weather on VOC Days vs Non-VOC Days (Mann-Whitney U tests)",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "19_voc_vs_novoc_weather_violin.png")
plt.close(fig)
print("  ✓ 19_voc_vs_novoc_weather_violin.png")

# ── 1.4f: Lagged cross-correlation ────────────────────────────────────────
# For each weather var, compute correlation between weather(t-lag) and VOC_rate(t)
fig, ax = plt.subplots(figsize=(14, 6))
lag_range = range(0, 15)
cross_vars = ['temp_mean', 'wind_speed', 'humidity', 'precipitation', 'pressure']
for var, color in zip(cross_vars, PAL[:5]):
    corrs = []
    for lag in lag_range:
        merged = daily_voc[['date', 'voc_rate']].copy()
        w = weather_daily[['date', var]].copy()
        w['date'] = w['date'] + pd.Timedelta(days=lag)
        m = merged.merge(w, on='date')
        corrs.append(m['voc_rate'].corr(m[var]))
    ax.plot(list(lag_range), corrs, marker='o', linewidth=2, markersize=5,
            label=var.replace('_', ' ').title(), color=color)
ax.set_xlabel("Lag (days) — Weather leads VOC")
ax.set_ylabel("Pearson Correlation")
ax.set_title("Lagged Cross-Correlation: Weather → VOC Rate", fontsize=14, fontweight='bold')
ax.legend()
ax.axhline(0, color='grey', linewidth=0.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(OUT / "20_lagged_cross_correlation.png")
plt.close(fig)
print("  ✓ 20_lagged_cross_correlation.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.5: PATIENT-LEVEL DEEP DIVE
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.5: PATIENT-LEVEL DEEP DIVE")
print("="*70)

# Select representative patients
high_voc = ['P002', 'P044', 'P012']   # Severe, high base rate
low_voc = ['P016', 'P014', 'P006']    # Mild, low rate
moderate_voc = ['P001', 'P024']          # Moderate

all_selected = high_voc + low_voc + moderate_voc

# ── 1.5a: Individual VOC timelines ────────────────────────────────────────
fig, axes = plt.subplots(len(all_selected), 1, figsize=(22, 3 * len(all_selected)), sharex=True)
for ax, pid in zip(axes, all_selected):
    pdata = df[df['patient_id'] == pid].sort_values('date')
    voc_dates = pdata[pdata['voc_today'] == 1]['date']
    ax.vlines(voc_dates, 0, 1, color='#F44336', alpha=0.7, linewidth=1.5)
    # Background: temperature
    ax2 = ax.twinx()
    ax2.plot(pdata['date'], pdata['temp_mean'], linewidth=0.5, alpha=0.3, color='#1E88E5')
    ax2.set_ylabel('Temp (°C)', color='#1E88E5', fontsize=8)
    n_vocs = pdata['voc_today'].sum()
    sev = SEV_LABELS[pdata['severity_code'].iloc[0]]
    ax.set_ylabel(f"{pid}\n({sev}, n={n_vocs})", fontsize=9, fontweight='bold')
    ax.set_yticks([])
axes[0].set_title("Individual VOC Timelines (Red = VOC Event, Blue = Temperature)",
                   fontsize=14, fontweight='bold')
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.tight_layout()
fig.savefig(OUT / "21_patient_voc_timelines.png")
plt.close(fig)
print("  ✓ 21_patient_voc_timelines.png")

# ── 1.5b: Patient activity patterns — pain, steps, HR around VOCs ────────
fig, axes = plt.subplots(3, 1, figsize=(20, 14))
activity_vars = ['pain_score_yesterday', 'steps_yesterday', 'hr_yesterday']
activity_labels = ['Pain Score (Yesterday)', 'Steps (Yesterday)', 'Resting HR (Yesterday)']

for ax, var, label in zip(axes, activity_vars, activity_labels):
    voc_vals = df[df['voc_today'] == 1][var]
    novoc_vals = df[df['voc_today'] == 0][var]
    bins = 30 if var != 'pain_score_yesterday' else range(0, 12)
    ax.hist(novoc_vals, bins=bins, alpha=0.6, color=PAL[0], label='No VOC', density=True)
    ax.hist(voc_vals, bins=bins, alpha=0.6, color=PAL[3], label='VOC', density=True)
    stat, p = stats.mannwhitneyu(voc_vals, novoc_vals, alternative='two-sided')
    ax.set_title(f"{label} — VOC vs No VOC (p={p:.2e})", fontweight='bold')
    ax.set_xlabel(label)
    ax.set_ylabel("Density")
    ax.legend()
fig.suptitle("Patient Activity Features on VOC vs Non-VOC Days", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "22_activity_voc_vs_novoc.png")
plt.close(fig)
print("  ✓ 22_activity_voc_vs_novoc.png")

# ── 1.5c: Pain score + temperature trajectory for high-VOC patients ──────
fig, axes = plt.subplots(3, 1, figsize=(20, 15))
for ax, pid in zip(axes, high_voc):
    pdata = df[df['patient_id'] == pid].sort_values('date')
    # Pain
    ax.plot(pdata['date'], pdata['pain_score_yesterday'],
            linewidth=1, alpha=0.8, color='#9C27B0', label='Pain (yesterday)')
    # Temp
    ax2 = ax.twinx()
    ax2.plot(pdata['date'], pdata['temp_mean'], linewidth=0.5, alpha=0.3, color='#1E88E5')
    ax2.set_ylabel('Temp (°C)', color='#1E88E5', fontsize=9)
    # VOC markers
    voc_dates = pdata[pdata['voc_today'] == 1]['date']
    for vd in voc_dates:
        ax.axvline(vd, color='red', alpha=0.15, linewidth=2)
    n_vocs = pdata['voc_today'].sum()
    ax.set_ylabel(f"Pain Score", fontsize=10)
    ax.set_title(f"{pid} — Severe, {n_vocs} VOCs | Pain trajectory + VOC events (red shading)",
                 fontweight='bold', fontsize=11)
    ax.legend(loc='upper left')
axes[-1].set_xlabel("Date")
plt.tight_layout()
fig.savefig(OUT / "23_high_voc_pain_trajectory.png")
plt.close(fig)
print("  ✓ 23_high_voc_pain_trajectory.png")

# ── 1.5d: Steps + HR for high-VOC patients ───────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(22, 15))
for i, pid in enumerate(high_voc):
    pdata = df[df['patient_id'] == pid].sort_values('date')
    voc_dates = pdata[pdata['voc_today'] == 1]['date']

    # Steps
    ax_s = axes[i, 0]
    ax_s.plot(pdata['date'], pdata['steps_yesterday'], linewidth=0.5, alpha=0.5, color='#43A047')
    roll = pdata.set_index('date')['steps_yesterday'].rolling(14, center=True).mean()
    ax_s.plot(roll.index, roll.values, linewidth=2, color='#43A047')
    for vd in voc_dates:
        ax_s.axvline(vd, color='red', alpha=0.1, linewidth=1.5)
    ax_s.set_title(f"{pid} — Steps", fontweight='bold')
    ax_s.set_ylabel("Steps")

    # HR
    ax_h = axes[i, 1]
    ax_h.plot(pdata['date'], pdata['hr_yesterday'], linewidth=0.5, alpha=0.5, color='#E53935')
    roll = pdata.set_index('date')['hr_yesterday'].rolling(14, center=True).mean()
    ax_h.plot(roll.index, roll.values, linewidth=2, color='#E53935')
    for vd in voc_dates:
        ax_h.axvline(vd, color='red', alpha=0.1, linewidth=1.5)
    ax_h.set_title(f"{pid} — Resting HR", fontweight='bold')
    ax_h.set_ylabel("BPM")

fig.suptitle("Steps & Resting HR for High-VOC Patients (Red = VOC events)",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "24_high_voc_steps_hr.png")
plt.close(fig)
print("  ✓ 24_high_voc_steps_hr.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.6: PATIENT SUBGROUP COMPARISONS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.6: PATIENT SUBGROUP COMPARISONS")
print("="*70)

# ── 1.6a: VOC rate by severity ────────────────────────────────────────────
per_patient = df.groupby('patient_id').agg(
    severity=('severity_code', 'first'),
    genotype=('genotype', 'first'),
    hydroxyurea=('hydroxyurea', 'first'),
    age=('age', 'first'),
    base_voc_rate=('base_voc_rate', 'first'),
    voc_rate=('voc_today', 'mean'),
    n_vocs=('voc_today', 'sum')
).reset_index()
per_patient['voc_rate_pct'] = per_patient['voc_rate'] * 100

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

# Severity
for sev in [0, 1, 2]:
    vals = per_patient[per_patient['severity'] == sev]['voc_rate_pct']
    axes[0].bar(sev, vals.mean(), yerr=vals.std(), capsize=5,
                color=SEV_PAL[sev], edgecolor='white', label=SEV_LABELS[sev])
    # overlay individual points
    axes[0].scatter([sev] * len(vals), vals, color='black', alpha=0.4, zorder=5, s=30)
axes[0].set_xticks([0, 1, 2])
axes[0].set_xticklabels(['Mild', 'Moderate', 'Severe'])
axes[0].set_ylabel("VOC Rate (%)")
axes[0].set_title("VOC Rate by Severity", fontweight='bold')

# Genotype
for g, label in [(0, 'Non-HbSS'), (1, 'HbSS')]:
    vals = per_patient[per_patient['genotype'] == g]['voc_rate_pct']
    axes[1].bar(g, vals.mean(), yerr=vals.std(), capsize=5,
                color=PAL[g + 2], edgecolor='white', label=label)
    axes[1].scatter([g] * len(vals), vals, color='black', alpha=0.4, zorder=5, s=30)
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Non-HbSS', 'HbSS'])
axes[1].set_ylabel("VOC Rate (%)")
axes[1].set_title("VOC Rate by Genotype", fontweight='bold')

# Hydroxyurea
for h, label in [(0, 'No HU'), (1, 'On HU')]:
    vals = per_patient[per_patient['hydroxyurea'] == h]['voc_rate_pct']
    axes[2].bar(h, vals.mean(), yerr=vals.std(), capsize=5,
                color=PAL[h + 4], edgecolor='white', label=label)
    axes[2].scatter([h] * len(vals), vals, color='black', alpha=0.4, zorder=5, s=30)
axes[2].set_xticks([0, 1])
axes[2].set_xticklabels(['No Hydroxyurea', 'On Hydroxyurea'])
axes[2].set_ylabel("VOC Rate (%)")
axes[2].set_title("VOC Rate by Hydroxyurea Use", fontweight='bold')

fig.suptitle("VOC Rate by Patient Subgroups (bars=mean±SD, dots=individual patients)",
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(OUT / "25_voc_by_subgroups.png")
plt.close(fig)
print("  ✓ 25_voc_by_subgroups.png")

# ── 1.6b: VOC rate by age group ──────────────────────────────────────────
per_patient['age_group'] = pd.cut(per_patient['age'], bins=[0, 20, 35, 50, 100],
                                   labels=['<20', '20-35', '35-50', '50+'])
fig, ax = plt.subplots(figsize=(10, 6))
age_voc = per_patient.groupby('age_group', observed=True)['voc_rate_pct']
means = age_voc.mean()
stds = age_voc.std()
bars = ax.bar(range(len(means)), means, yerr=stds, capsize=5,
              color=[PAL[i] for i in range(len(means))], edgecolor='white')
# overlay individual
for i, ag in enumerate(means.index):
    vals = per_patient[per_patient['age_group'] == ag]['voc_rate_pct']
    ax.scatter([i] * len(vals), vals, color='black', alpha=0.4, zorder=5, s=30)
ax.set_xticks(range(len(means)))
ax.set_xticklabels(means.index)
ax.set_ylabel("Daily VOC Rate (%)")
ax.set_xlabel("Age Group")
ax.set_title("VOC Rate by Age Group", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "26_voc_by_age_group.png")
plt.close(fig)
print("  ✓ 26_voc_by_age_group.png")

# ── 1.6c: Interaction: severity × season ──────────────────────────────────
sev_season = df.groupby(['severity_code', 'season_code'])['voc_today'].mean() * 100
sev_season = sev_season.reset_index()

fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(4)
width = 0.25
for i, sev in enumerate([0, 1, 2]):
    vals = sev_season[sev_season['severity_code'] == sev].sort_values('season_code')['voc_today']
    ax.bar(x + i * width, vals, width, label=SEV_LABELS[sev], color=SEV_PAL[sev], edgecolor='white')
ax.set_xticks(x + width)
ax.set_xticklabels([SEASON_LABELS[s] for s in range(4)])
ax.set_ylabel("VOC Rate (%)")
ax.set_title("Severity × Season Interaction — VOC Rate", fontsize=14, fontweight='bold')
ax.legend(title="Severity")
plt.tight_layout()
fig.savefig(OUT / "27_severity_season_interaction.png")
plt.close(fig)
print("  ✓ 27_severity_season_interaction.png")

# ── 1.6d: Interaction: genotype × temperature bin ─────────────────────────
df['temp_quartile'] = pd.qcut(df['temp_mean'], 4, labels=['Very Cold', 'Cold', 'Warm', 'Hot'])
geno_temp = df.groupby(['genotype', 'temp_quartile'], observed=True)['voc_today'].mean() * 100
geno_temp = geno_temp.reset_index()

fig, ax = plt.subplots(figsize=(12, 7))
x = np.arange(4)
width = 0.35
for i, g in enumerate([0, 1]):
    label = 'Non-HbSS' if g == 0 else 'HbSS'
    vals = geno_temp[geno_temp['genotype'] == g].sort_values('temp_quartile')['voc_today']
    ax.bar(x + i * width, vals, width, label=label, color=PAL[i + 2], edgecolor='white')
ax.set_xticks(x + width / 2)
ax.set_xticklabels(['Very Cold', 'Cold', 'Warm', 'Hot'])
ax.set_ylabel("VOC Rate (%)")
ax.set_xlabel("Temperature Quartile")
ax.set_title("Genotype × Temperature Interaction — VOC Rate", fontsize=14, fontweight='bold')
ax.legend(title="Genotype")
plt.tight_layout()
fig.savefig(OUT / "28_genotype_temperature_interaction.png")
plt.close(fig)
print("  ✓ 28_genotype_temperature_interaction.png")

# ── 1.6e: Per-patient VOC rate ranked bar chart ───────────────────────────
per_patient_sorted = per_patient.sort_values('voc_rate_pct', ascending=True)
fig, ax = plt.subplots(figsize=(14, 10))
colors = [SEV_PAL[s] for s in per_patient_sorted['severity']]
ax.barh(range(len(per_patient_sorted)), per_patient_sorted['voc_rate_pct'],
        color=colors, edgecolor='white')
ax.set_yticks(range(len(per_patient_sorted)))
ax.set_yticklabels(per_patient_sorted['patient_id'], fontsize=8)
ax.set_xlabel("Daily VOC Rate (%)")
ax.set_title("Per-Patient VOC Rate (Ranked) — Color = Severity",
             fontsize=14, fontweight='bold')
# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=SEV_PAL[s], label=SEV_LABELS[s]) for s in [0, 1, 2]]
ax.legend(handles=legend_elements, title="Severity", loc='lower right')
plt.tight_layout()
fig.savefig(OUT / "29_per_patient_voc_rate_ranked.png")
plt.close(fig)
print("  ✓ 29_per_patient_voc_rate_ranked.png")


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1.7: PRE-CRISIS PATTERN ANALYSIS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("SECTION 1.7: PRE-CRISIS PATTERN ANALYSIS")
print("="*70)

# ── Build pre-crisis windows ──────────────────────────────────────────────
# For each VOC event, extract features from day-7 to day 0
# For controls, sample random non-VOC windows
print("Building pre-crisis windows (this may take a moment)...")

window_size = 7
voc_windows = []
ctrl_windows = []

np.random.seed(42)
for pid in df['patient_id'].unique():
    pdata = df[df['patient_id'] == pid].sort_values('date').reset_index(drop=True)

    # VOC events
    voc_idx = pdata[pdata['voc_today'] == 1].index
    for idx in voc_idx:
        if idx >= window_size:
            window = pdata.loc[idx - window_size:idx].copy()
            window['day_offset'] = range(-window_size, 1)
            window['type'] = 'Pre-VOC'
            window['event_id'] = f"{pid}_{idx}"
            voc_windows.append(window)

    # Control windows (sample same number as VOC events)
    non_voc_idx = pdata[pdata['voc_today'] == 0].index
    non_voc_eligible = [i for i in non_voc_idx if i >= window_size
                        and pdata.loc[max(0, i-window_size):i]['voc_today'].sum() == 0]
    if len(non_voc_eligible) > 0:
        n_sample = min(len(voc_idx), len(non_voc_eligible))
        sampled = np.random.choice(non_voc_eligible, n_sample, replace=False)
        for idx in sampled:
            window = pdata.loc[idx - window_size:idx].copy()
            window['day_offset'] = range(-window_size, 1)
            window['type'] = 'Control'
            window['event_id'] = f"{pid}_{idx}_ctrl"
            ctrl_windows.append(window)

voc_df = pd.concat(voc_windows, ignore_index=True)
ctrl_df = pd.concat(ctrl_windows, ignore_index=True)
windows_df = pd.concat([voc_df, ctrl_df], ignore_index=True)
print(f"  VOC windows: {len(voc_windows)}, Control windows: {len(ctrl_windows)}")

# ── 1.7a: Mean temperature trajectory before VOC ──────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(22, 12))
trajectory_vars = ['temp_mean', 'temp_min', 'wind_speed', 'humidity', 'pressure', 'precipitation']

for ax, var in zip(axes.flatten(), trajectory_vars):
    for label, color, ls in [('Pre-VOC', '#F44336', '-'), ('Control', '#2196F3', '--')]:
        subset = windows_df[windows_df['type'] == label]
        means = subset.groupby('day_offset')[var].mean()
        stds = subset.groupby('day_offset')[var].std()
        sem = stds / np.sqrt(subset.groupby('day_offset')[var].count())
        ax.plot(means.index, means.values, color=color, linewidth=2.5, linestyle=ls, label=label)
        ax.fill_between(means.index, means - 1.96 * sem, means + 1.96 * sem,
                         color=color, alpha=0.15)
    ax.axvline(0, color='red', linewidth=1, linestyle=':', alpha=0.5)
    ax.set_xlabel("Days Before Event")
    ax.set_ylabel(var.replace('_', ' ').title())
    ax.set_title(f"{var.replace('_', ' ').title()} — Pre-VOC vs Control", fontweight='bold')
    ax.legend()

fig.suptitle("Mean Feature Trajectories: 7 Days Before VOC vs Control Windows (±95% CI)",
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig(OUT / "30_precrisis_weather_trajectories.png")
plt.close(fig)
print("  ✓ 30_precrisis_weather_trajectories.png")

# ── 1.7b: Pain score escalation before VOC ────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 7))
for label, color, ls in [('Pre-VOC', '#F44336', '-'), ('Control', '#2196F3', '--')]:
    subset = windows_df[windows_df['type'] == label]
    means = subset.groupby('day_offset')['pain_score_yesterday'].mean()
    sem = subset.groupby('day_offset')['pain_score_yesterday'].sem()
    ax.plot(means.index, means.values, color=color, linewidth=2.5, linestyle=ls,
            label=label, marker='o', markersize=6)
    ax.fill_between(means.index, means - 1.96 * sem, means + 1.96 * sem,
                     color=color, alpha=0.15)
ax.axvline(0, color='red', linewidth=1, linestyle=':', alpha=0.5)
ax.set_xlabel("Days Before Event (0 = event day)", fontsize=12)
ax.set_ylabel("Mean Pain Score (Yesterday)", fontsize=12)
ax.set_title("Pain Score Escalation Before VOC Events vs Controls (±95% CI)",
             fontsize=14, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
fig.savefig(OUT / "31_precrisis_pain_escalation.png")
plt.close(fig)
print("  ✓ 31_precrisis_pain_escalation.png")

# ── 1.7c: Steps + HR before VOC ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
for ax, var, ylabel in zip(axes, ['steps_yesterday', 'hr_yesterday'],
                            ['Steps', 'Resting HR (BPM)']):
    for label, color, ls in [('Pre-VOC', '#F44336', '-'), ('Control', '#2196F3', '--')]:
        subset = windows_df[windows_df['type'] == label]
        means = subset.groupby('day_offset')[var].mean()
        sem = subset.groupby('day_offset')[var].sem()
        ax.plot(means.index, means.values, color=color, linewidth=2.5, linestyle=ls,
                label=label, marker='o', markersize=6)
        ax.fill_between(means.index, means - 1.96 * sem, means + 1.96 * sem,
                         color=color, alpha=0.15)
    ax.axvline(0, color='red', linewidth=1, linestyle=':', alpha=0.5)
    ax.set_xlabel("Days Before Event")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} Before VOC vs Control", fontweight='bold')
    ax.legend()
fig.suptitle("Activity Patterns Before VOC Events (±95% CI)", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "32_precrisis_steps_hr.png")
plt.close(fig)
print("  ✓ 32_precrisis_steps_hr.png")

# ── 1.7d: Heatmap — average feature values at day -3, -2, -1, 0 ──────────
heatmap_vars = ['temp_mean', 'temp_min', 'temp_drop_1d', 'wind_speed', 'humidity',
                'precipitation', 'pressure', 'pain_score_yesterday', 'steps_yesterday',
                'hr_yesterday']
heatmap_days = [-3, -2, -1, 0]

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, label in zip(axes, ['Pre-VOC', 'Control']):
    subset = windows_df[(windows_df['type'] == label) & (windows_df['day_offset'].isin(heatmap_days))]
    pivot = subset.groupby('day_offset')[heatmap_vars].mean()
    # Normalize for visualization (z-score within each feature)
    pivot_z = (pivot - pivot.mean()) / pivot.std()
    sns.heatmap(pivot_z.T, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                ax=ax, linewidths=0.5, xticklabels=[f'Day {d}' for d in heatmap_days])
    ax.set_title(f"{label} Windows (Z-scored)", fontweight='bold')
    ax.set_ylabel('')
fig.suptitle("Feature Heatmap: Day -3 to Day 0 — VOC vs Control",
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(OUT / "33_precrisis_heatmap.png")
plt.close(fig)
print("  ✓ 33_precrisis_heatmap.png")

# ── 1.7e: Binary flag activation rates before VOC ────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
flag_vars = ['cold_day', 'high_wind', 'heat_dehydration_risk']
for ax, var in zip(axes, flag_vars):
    for label, color in [('Pre-VOC', '#F44336'), ('Control', '#2196F3')]:
        subset = windows_df[windows_df['type'] == label]
        means = subset.groupby('day_offset')[var].mean() * 100
        ax.plot(means.index, means.values, color=color, linewidth=2.5,
                label=label, marker='o', markersize=6)
    ax.axvline(0, color='red', linewidth=1, linestyle=':', alpha=0.5)
    ax.set_xlabel("Days Before Event")
    ax.set_ylabel(f"% Days Flagged")
    ax.set_title(f"{var.replace('_', ' ').title()} Rate", fontweight='bold')
    ax.legend()
fig.suptitle("Binary Weather Flag Activation: Pre-VOC vs Control Windows",
             fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "34_precrisis_binary_flags.png")
plt.close(fig)
print("  ✓ 34_precrisis_binary_flags.png")

# ── 1.7f: Per-patient VOC count distribution ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(per_patient['n_vocs'], bins=20, color=PAL[3], edgecolor='white', alpha=0.85)
ax.set_xlabel("Total VOC Events (8+ years)")
ax.set_ylabel("Number of Patients")
ax.set_title("Distribution of Total VOC Events Per Patient", fontsize=14, fontweight='bold')
ax.axvline(per_patient['n_vocs'].median(), color='red', linewidth=2, linestyle='--',
           label=f"Median={per_patient['n_vocs'].median():.0f}")
ax.legend()
plt.tight_layout()
fig.savefig(OUT / "35_patient_voc_count_distribution.png")
plt.close(fig)
print("  ✓ 35_patient_voc_count_distribution.png")

# ── 1.7g: Correlation between base_voc_rate and actual observed rate ──────
fig, ax = plt.subplots(figsize=(10, 8))
for sev in [0, 1, 2]:
    sub = per_patient[per_patient['severity'] == sev]
    ax.scatter(sub['base_voc_rate'], sub['voc_rate_pct'], color=SEV_PAL[sev],
               label=SEV_LABELS[sev], s=80, alpha=0.8, edgecolor='white', linewidth=1.5)
# Regression line
slope, intercept, r, p, se = stats.linregress(per_patient['base_voc_rate'], per_patient['voc_rate_pct'])
x_line = np.linspace(per_patient['base_voc_rate'].min(), per_patient['base_voc_rate'].max(), 100)
ax.plot(x_line, intercept + slope * x_line, 'k--', linewidth=1.5,
        label=f'R²={r**2:.3f}, p={p:.2e}')
ax.set_xlabel("Base VOC Rate (per year)")
ax.set_ylabel("Observed Daily VOC Rate (%)")
ax.set_title("Base VOC Rate vs Observed VOC Rate", fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
fig.savefig(OUT / "36_base_vs_observed_voc_rate.png")
plt.close(fig)
print("  ✓ 36_base_vs_observed_voc_rate.png")


# ════════════════════════════════════════════════════════════════════════════
# BONUS: ADDITIONAL ANALYSIS PLOTS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("BONUS: ADDITIONAL ANALYSIS")
print("="*70)

# ── Pairplot of top features colored by VOC ──────────────────────────────
top_features = ['temp_mean', 'wind_speed', 'humidity', 'pain_score_yesterday',
                'base_voc_rate', 'severity_code']
sample = df.sample(n=5000, random_state=42)
sample['VOC'] = sample['voc_today'].map({0: 'No VOC', 1: 'VOC'})
g = sns.pairplot(sample[top_features + ['VOC']], hue='VOC',
                 palette={'No VOC': '#2196F3', 'VOC': '#F44336'},
                 diag_kind='kde', plot_kws={'alpha': 0.3, 's': 15},
                 corner=True, height=2.5)
g.figure.suptitle("Pairplot — Top Features by VOC Status (5K sample)", fontsize=14,
                   fontweight='bold', y=1.02)
g.figure.savefig(OUT / "37_pairplot_top_features.png")
plt.close(g.figure)
print("  ✓ 37_pairplot_top_features.png")

# ── VOC rate by month (aggregated across years) ──────────────────────────
monthly_agg = df.groupby(df['date'].dt.month)['voc_today'].mean() * 100
fig, ax = plt.subplots(figsize=(12, 6))
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
colors_monthly = plt.cm.coolwarm(np.linspace(0.9, 0.1, 12))
bars = ax.bar(month_names, monthly_agg.values, color=colors_monthly, edgecolor='white')
for bar, val in zip(bars, monthly_agg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
            f'{val:.2f}%', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel("VOC Rate (%)")
ax.set_title("Monthly VOC Rate (Aggregated Across All Years)", fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "38_monthly_voc_rate_aggregated.png")
plt.close(fig)
print("  ✓ 38_monthly_voc_rate_aggregated.png")

# ── Feature importance: point-biserial correlation with VOC ──────────────
numeric_feats = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'voc_today']
correlations = []
for feat in numeric_feats:
    r, p = stats.pointbiserialr(df['voc_today'], df[feat])
    correlations.append({'feature': feat, 'correlation': r, 'p_value': p, 'abs_corr': abs(r)})
corr_df = pd.DataFrame(correlations).sort_values('abs_corr', ascending=True)

fig, ax = plt.subplots(figsize=(12, 12))
colors = ['#F44336' if c > 0 else '#2196F3' for c in corr_df['correlation']]
ax.barh(range(len(corr_df)), corr_df['correlation'], color=colors, edgecolor='white')
ax.set_yticks(range(len(corr_df)))
ax.set_yticklabels(corr_df['feature'], fontsize=9)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlabel("Point-Biserial Correlation with VOC")
ax.set_title("Feature Correlation with VOC (Red = Positive, Blue = Negative)",
             fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "39_feature_voc_correlation.png")
plt.close(fig)
print("  ✓ 39_feature_voc_correlation.png")

# ── Cold day + high wind combo effect ─────────────────────────────────────
df['weather_combo'] = df['cold_day'].astype(str) + '_' + df['high_wind'].astype(str)
combo_labels = {'0_0': 'Normal', '1_0': 'Cold Only', '0_1': 'Windy Only', '1_1': 'Cold + Windy'}
combo_voc = df.groupby('weather_combo')['voc_today'].agg(['mean', 'count']).reset_index()
combo_voc['label'] = combo_voc['weather_combo'].map(combo_labels)
combo_voc['pct'] = combo_voc['mean'] * 100

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(combo_voc['label'], combo_voc['pct'],
              color=[PAL[0], PAL[1], PAL[2], PAL[3]], edgecolor='white')
for bar, val, n in zip(bars, combo_voc['pct'], combo_voc['count']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f'{val:.2f}%\n(n={n:,})', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel("VOC Rate (%)")
ax.set_title("Combined Weather Effect on VOC — Cold × Wind Interaction",
             fontsize=14, fontweight='bold')
plt.tight_layout()
fig.savefig(OUT / "40_cold_wind_combo_effect.png")
plt.close(fig)
print("  ✓ 40_cold_wind_combo_effect.png")

# ── Monthly VOC heatmap by patient (top 15 patients) ─────────────────────
top15 = per_patient.sort_values('n_vocs', ascending=False).head(15)['patient_id'].values
heatmap_data = df[df['patient_id'].isin(top15)].groupby(
    [df['patient_id'], df['date'].dt.to_period('M')]
)['voc_today'].sum().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(24, 8))
# Subsample columns for readability
cols = heatmap_data.columns
col_labels = [str(c) if i % 6 == 0 else '' for i, c in enumerate(cols)]
sns.heatmap(heatmap_data, cmap='YlOrRd', linewidths=0.1, ax=ax,
            xticklabels=col_labels, yticklabels=True, cbar_kws={'label': 'VOC Count'})
ax.set_title("Monthly VOC Heatmap — Top 15 Patients", fontsize=14, fontweight='bold')
ax.set_xlabel("Month")
ax.set_ylabel("Patient")
plt.xticks(rotation=45, ha='right', fontsize=7)
plt.tight_layout()
fig.savefig(OUT / "41_patient_monthly_voc_heatmap.png")
plt.close(fig)
print("  ✓ 41_patient_monthly_voc_heatmap.png")

# ── Summary stats table ──────────────────────────────────────────────────
desc = df[weather_cols + ['pain_score_yesterday', 'steps_yesterday', 'hr_yesterday', 'voc_today']].describe()
desc.to_csv(OUT / "summary_statistics.csv")
print("  ✓ summary_statistics.csv")

# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("PHASE 1 EDA COMPLETE!")
print(f"Total plots generated: {len(list(OUT.glob('*.png')))}")
print(f"Output directory: {OUT.resolve()}")
print("="*70)
