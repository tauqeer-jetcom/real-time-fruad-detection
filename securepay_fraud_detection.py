"""
SecurePay FinTech — Unsupervised Anomaly Detection System
=========================================================
Phase 1: Data Analysis & Preprocessing
Phase 2: Isolation Forest + Local Outlier Factor
Phase 3: Evaluation & Threshold Tuning
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             precision_recall_curve, average_precision_score,
                             confusion_matrix, classification_report)
from sklearn.datasets import make_classification

# ─────────────────────────────────────────────
# 0. REPRODUCIBLE SYNTHETIC DATASET
#    Mimics the Kaggle creditcardfraud structure:
#    28 PCA features (V1–V28), Amount, Time, Class
# ─────────────────────────────────────────────
np.random.seed(42)
N_TOTAL   = 10_000
FRAUD_PCT = 0.0172          # ~1.72% fraud — realistic imbalance

n_fraud  = int(N_TOTAL * FRAUD_PCT)
n_normal = N_TOTAL - n_fraud

# Normal transactions: 28-D Gaussian
V_normal = np.random.randn(n_normal, 28)
Amount_normal = np.abs(np.random.exponential(scale=90, size=n_normal))
Time_normal   = np.sort(np.random.uniform(0, 172800, n_normal))

# Fraudulent transactions: shifted / scaled to be distinguishable
V_fraud = np.random.randn(n_fraud, 28) * 1.8 + np.random.choice([-3, 3], size=(n_fraud, 28))
Amount_fraud = np.abs(np.random.exponential(scale=300, size=n_fraud))
Time_fraud   = np.random.uniform(0, 172800, n_fraud)

V_all      = np.vstack([V_normal, V_fraud])
Amount_all = np.concatenate([Amount_normal, Amount_fraud])
Time_all   = np.concatenate([Time_normal, Time_fraud])
Class_all  = np.array([0]*n_normal + [1]*n_fraud)

cols = [f'V{i}' for i in range(1, 29)]
df = pd.DataFrame(V_all, columns=cols)
df['Amount'] = Amount_all
df['Time']   = Time_all
df['Class']  = Class_all
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("="*60)
print("  SecurePay — Anomaly Detection Pipeline")
print("="*60)
print(f"\n[DATA]  Total transactions : {len(df):,}")
print(f"        Normal            : {(df.Class==0).sum():,}")
print(f"        Fraud             : {(df.Class==1).sum():,}")
print(f"        Fraud rate        : {df.Class.mean()*100:.2f}%")

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
C_NORM  = '#2196F3'   # blue  — normal
C_FRAUD = '#F44336'   # red   — fraud
C_IF    = '#9C27B0'   # purple
C_LOF   = '#FF9800'   # orange
C_BG    = '#FAFAFA'
C_DARK  = '#1A1A2E'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.facecolor': C_BG,
    'figure.facecolor': 'white',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
})

# ═══════════════════════════════════════════════
# FIGURE 1 — EDA Dashboard
# ═══════════════════════════════════════════════
fig1, axes = plt.subplots(2, 3, figsize=(16, 9))
fig1.suptitle('SecurePay FinTech  ·  EDA Dashboard',
              fontsize=16, fontweight='bold', color=C_DARK, y=0.98)

# 1-A  Class imbalance bar
ax = axes[0, 0]
counts = df.Class.value_counts()
bars = ax.bar(['Normal', 'Fraud'], counts.values,
              color=[C_NORM, C_FRAUD], edgecolor='white', linewidth=1.5,
              width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
            f'{val:,}', ha='center', va='bottom', fontweight='bold', fontsize=10)
ax.set_title('Class Distribution (Imbalance)')
ax.set_ylabel('Transaction Count')
ax.set_yscale('log')
ax.annotate('⚠ Extreme\nImbalance', xy=(1, counts[1]), xytext=(1.15, counts[1]*5),
            fontsize=8, color=C_FRAUD, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color=C_FRAUD))

# 1-B  Amount distribution (log scale)
ax = axes[0, 1]
for cls, col, lbl in [(0, C_NORM, 'Normal'), (1, C_FRAUD, 'Fraud')]:
    subset = df[df.Class == cls]['Amount']
    ax.hist(np.log1p(subset), bins=50, color=col, alpha=0.65,
            edgecolor='none', label=lbl, density=True)
ax.set_title('Transaction Amount (log scale)')
ax.set_xlabel('log(1 + Amount)  [USD]')
ax.set_ylabel('Density')
ax.legend(framealpha=0.8)

# 1-C  Time distribution
ax = axes[0, 2]
ax.scatter(df[df.Class==0]['Time']/3600, df[df.Class==0]['Amount'],
           s=2, alpha=0.2, color=C_NORM, label='Normal')
ax.scatter(df[df.Class==1]['Time']/3600, df[df.Class==1]['Amount'],
           s=12, alpha=0.7, color=C_FRAUD, label='Fraud', zorder=5)
ax.set_title('Amount vs Time of Day')
ax.set_xlabel('Hours elapsed')
ax.set_ylabel('Amount (USD)')
ax.legend(markerscale=4, framealpha=0.9)

# 1-D  Correlation heatmap (first 10 V features)
ax = axes[1, 0]
feats = [f'V{i}' for i in range(1, 11)]
corr  = df[feats].corr()
im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=45, ha='right', fontsize=7)
ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats, fontsize=7)
ax.set_title('Feature Correlation (V1–V10)')
plt.colorbar(im, ax=ax, fraction=0.046)
ax.grid(False)

# 1-E  V1 vs V2 — class separation
ax = axes[1, 1]
ax.scatter(df[df.Class==0]['V1'], df[df.Class==0]['V2'],
           s=3, alpha=0.15, color=C_NORM, label='Normal')
ax.scatter(df[df.Class==1]['V1'], df[df.Class==1]['V2'],
           s=20, alpha=0.8, color=C_FRAUD, label='Fraud', zorder=5)
ax.set_title('Feature Space: V1 vs V2')
ax.set_xlabel('V1'); ax.set_ylabel('V2')
ax.legend(markerscale=3, framealpha=0.9)

# 1-F  Amount statistics table
ax = axes[1, 2]
ax.axis('off')
stats = df.groupby('Class')['Amount'].describe()[['mean','std','50%','max']].round(2)
stats.index = ['Normal', 'Fraud']
stats.columns = ['Mean', 'Std Dev', 'Median', 'Max']
tbl = ax.table(cellText=stats.values,
               rowLabels=stats.index,
               colLabels=stats.columns,
               cellLoc='center', loc='center',
               bbox=[0.05, 0.3, 0.9, 0.55])
tbl.auto_set_font_size(False); tbl.set_fontsize(10)
for (r, c), cell in tbl.get_celld().items():
    if r == 0 or c == -1:
        cell.set_facecolor(C_DARK); cell.set_text_props(color='white', fontweight='bold')
    elif r == 2:
        cell.set_facecolor('#FFEBEE')
    else:
        cell.set_facecolor('#E3F2FD')
    cell.set_edgecolor('white')
ax.set_title('Amount Statistics by Class', pad=40)

fig1.tight_layout(rect=[0, 0, 1, 0.96])
fig1.savefig('/home/claude/fig1_eda.png', dpi=150, bbox_inches='tight')
plt.close(fig1)
print("\n[Fig 1]  EDA Dashboard saved.")

# ═══════════════════════════════════════════════
# PHASE 1 — PREPROCESSING
# ═══════════════════════════════════════════════
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Time']

scaler = RobustScaler()
X_scaled = scaler.fit_transform(df[feature_cols])
y_true   = df['Class'].values

# Train only on normal — unsupervised baseline
X_normal = X_scaled[y_true == 0]

print(f"\n[PREP]  RobustScaler applied on {len(feature_cols)} features.")
print(f"        Training set (normal only): {X_normal.shape[0]:,} samples")

# ═══════════════════════════════════════════════
# PHASE 2 — MODEL BUILDING
# ═══════════════════════════════════════════════
contamination = n_fraud / N_TOTAL   # true contamination rate

# --- Isolation Forest ---
print("\n[MODEL] Training Isolation Forest …")
iso = IsolationForest(n_estimators=200,
                      contamination=contamination,
                      random_state=42, n_jobs=-1)
iso.fit(X_normal)
# score_samples returns negative average path length → more negative = more anomalous
if_scores_raw = iso.score_samples(X_scaled)          # higher = more normal
if_scores     = -if_scores_raw                        # flip: higher = more anomalous

# --- Local Outlier Factor (novelty=True → fit on normal, predict on all) ---
print("[MODEL] Training Local Outlier Factor …")
lof = LocalOutlierFactor(n_neighbors=20,
                         novelty=True,
                         contamination=contamination,
                         n_jobs=-1)
lof.fit(X_normal)
lof_scores_raw = lof.score_samples(X_scaled)         # higher = more normal
lof_scores     = -lof_scores_raw                      # flip: higher = more anomalous

print("[MODEL] Both models trained on normal transactions only.")

# ═══════════════════════════════════════════════
# PHASE 3 — EVALUATION
# ═══════════════════════════════════════════════
# --- Precision-Recall curves ---
if_prec,  if_rec,  if_thresh  = precision_recall_curve(y_true, if_scores)
lof_prec, lof_rec, lof_thresh = precision_recall_curve(y_true, lof_scores)

if_ap  = average_precision_score(y_true, if_scores)
lof_ap = average_precision_score(y_true, lof_scores)

# --- Optimal threshold = max F1 ---
def best_threshold(prec, rec, thresh):
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    idx = np.argmax(f1)
    return thresh[idx], prec[idx], rec[idx], f1[idx]

if_best_t,  if_bp,  if_br,  if_bf  = best_threshold(if_prec,  if_rec,  if_thresh)
lof_best_t, lof_bp, lof_br, lof_bf = best_threshold(lof_prec, lof_rec, lof_thresh)

if_pred_opt  = (if_scores  >= if_best_t).astype(int)
lof_pred_opt = (lof_scores >= lof_best_t).astype(int)

print("\n" + "─"*60)
print(f"  Isolation Forest  (AP={if_ap:.3f})")
print(f"    Optimal Threshold : {if_best_t:.4f}")
print(f"    Precision         : {if_bp:.3f}")
print(f"    Recall            : {if_br:.3f}")
print(f"    F1-Score          : {if_bf:.3f}")
print("─"*60)
print(f"  Local Outlier Factor  (AP={lof_ap:.3f})")
print(f"    Optimal Threshold : {lof_best_t:.4f}")
print(f"    Precision         : {lof_bp:.3f}")
print(f"    Recall            : {lof_br:.3f}")
print(f"    F1-Score          : {lof_bf:.3f}")
print("─"*60)

# ═══════════════════════════════════════════════
# FIGURE 2 — Model Evaluation Dashboard
# ═══════════════════════════════════════════════
fig2 = plt.figure(figsize=(18, 12))
fig2.suptitle('SecurePay FinTech  ·  Anomaly Detection — Model Evaluation',
              fontsize=16, fontweight='bold', color=C_DARK, y=0.99)
gs = gridspec.GridSpec(3, 4, figure=fig2, hspace=0.45, wspace=0.35)

# ── 2-A  Anomaly score distributions (IF) ──
ax = fig2.add_subplot(gs[0, :2])
ax.hist(if_scores[y_true==0], bins=80, color=C_NORM,  alpha=0.6,
        density=True, label='Normal', edgecolor='none')
ax.hist(if_scores[y_true==1], bins=40, color=C_FRAUD, alpha=0.75,
        density=True, label='Fraud',  edgecolor='none')
ax.axvline(if_best_t, color='black', ls='--', lw=1.5,
           label=f'Optimal threshold = {if_best_t:.3f}')
ax.set_title('Isolation Forest — Anomaly Score Distribution')
ax.set_xlabel('Anomaly Score (higher → more suspicious)')
ax.set_ylabel('Density')
ax.legend(fontsize=8)

# ── 2-B  Anomaly score distributions (LOF) ──
ax = fig2.add_subplot(gs[0, 2:])
ax.hist(lof_scores[y_true==0], bins=80, color=C_NORM,  alpha=0.6,
        density=True, label='Normal', edgecolor='none')
ax.hist(lof_scores[y_true==1], bins=40, color=C_FRAUD, alpha=0.75,
        density=True, label='Fraud',  edgecolor='none')
ax.axvline(lof_best_t, color='black', ls='--', lw=1.5,
           label=f'Optimal threshold = {lof_best_t:.3f}')
ax.set_title('Local Outlier Factor — Anomaly Score Distribution')
ax.set_xlabel('Anomaly Score (higher → more suspicious)')
ax.set_ylabel('Density')
ax.legend(fontsize=8)

# ── 2-C  Precision-Recall Curve ──
ax = fig2.add_subplot(gs[1, :2])
ax.plot(if_rec,  if_prec,  color=C_IF,  lw=2.2, label=f'Isolation Forest  (AP={if_ap:.3f})')
ax.plot(lof_rec, lof_prec, color=C_LOF, lw=2.2, label=f'LOF               (AP={lof_ap:.3f})')
ax.scatter([if_br],  [if_bp],  color=C_IF,  s=120, zorder=5, marker='*',
           label=f'IF optimal  F1={if_bf:.3f}')
ax.scatter([lof_br], [lof_bp], color=C_LOF, s=120, zorder=5, marker='*',
           label=f'LOF optimal F1={lof_bf:.3f}')
ax.set_title('Precision-Recall Curve')
ax.set_xlabel('Recall  (Fraud caught / Total Fraud)')
ax.set_ylabel('Precision  (True Fraud / All Flagged)')
ax.legend(fontsize=8.5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)

# ── 2-D  Threshold vs Precision / Recall (IF) ──
ax = fig2.add_subplot(gs[1, 2:])
ax.plot(if_thresh, if_prec[:-1],  color=C_IF,   lw=2,   label='Precision')
ax.plot(if_thresh, if_rec[:-1],   color=C_FRAUD, lw=2,   label='Recall')
f1_line = 2*if_prec[:-1]*if_rec[:-1]/(if_prec[:-1]+if_rec[:-1]+1e-9)
ax.plot(if_thresh, f1_line,        color='black', lw=1.8, ls='--', label='F1-Score')
ax.axvline(if_best_t, color='gray', ls=':', lw=1.2, alpha=0.8)
ax.fill_betweenx([0,1], if_best_t-0.01, if_best_t+0.01, alpha=0.15, color='gray')
ax.set_title('IF: Threshold vs Precision / Recall')
ax.set_xlabel('Decision Threshold')
ax.set_ylabel('Score')
ax.legend(fontsize=8.5)
ax.set_xlim(if_thresh.min(), np.percentile(if_thresh, 99))
ax.set_ylim(0, 1.05)

# ── 2-E  PCA 2D visualisation (IF) ──
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

ax = fig2.add_subplot(gs[2, :2])
# Normal predicted correctly
mask_tn = (if_pred_opt==0) & (y_true==0)
mask_tp = (if_pred_opt==1) & (y_true==1)
mask_fp = (if_pred_opt==1) & (y_true==0)
mask_fn = (if_pred_opt==0) & (y_true==1)
ax.scatter(X_pca[mask_tn,0], X_pca[mask_tn,1], s=3,  alpha=0.15, color=C_NORM,  label='TN (Normal)')
ax.scatter(X_pca[mask_tp,0], X_pca[mask_tp,1], s=30, alpha=0.85, color=C_FRAUD, label='TP (Fraud caught)', zorder=5)
ax.scatter(X_pca[mask_fp,0], X_pca[mask_fp,1], s=15, alpha=0.5,  color='orange', label='FP (False alarm)', zorder=4)
ax.scatter(X_pca[mask_fn,0], X_pca[mask_fn,1], s=30, alpha=0.85, color='black',  marker='x', label='FN (Missed fraud)', zorder=6)
ax.set_title('PCA 2D — Isolation Forest Predictions')
ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
ax.legend(fontsize=7.5, markerscale=1.8)

# ── 2-F  Metrics comparison bar chart ──
ax = fig2.add_subplot(gs[2, 2:])
metrics_labels = ['Precision', 'Recall', 'F1-Score', 'Avg Precision']
if_vals  = [if_bp,  if_br,  if_bf,  if_ap]
lof_vals = [lof_bp, lof_br, lof_bf, lof_ap]
x = np.arange(len(metrics_labels))
w = 0.35
bars1 = ax.bar(x - w/2, if_vals,  w, color=C_IF,  label='Isolation Forest', edgecolor='white')
bars2 = ax.bar(x + w/2, lof_vals, w, color=C_LOF, label='LOF',              edgecolor='white')
for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.set_title('Model Comparison: Key Metrics')
ax.set_xticks(x); ax.set_xticklabels(metrics_labels)
ax.set_ylabel('Score'); ax.set_ylim(0, 1.15)
ax.legend()

fig2.savefig('/home/claude/fig2_evaluation.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("\n[Fig 2]  Evaluation Dashboard saved.")

# ═══════════════════════════════════════════════
# FIGURE 3 — Business Scenario Analysis
# ═══════════════════════════════════════════════
fig3, axes = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle('SecurePay FinTech  ·  Threshold Scenario Analysis (Isolation Forest)',
              fontsize=14, fontweight='bold', color=C_DARK)

# Compute metrics across a range of thresholds
thresholds = np.linspace(if_scores.min(), np.percentile(if_scores, 99), 300)
precisions, recalls, f1s, flag_rates = [], [], [], []
for t in thresholds:
    pred = (if_scores >= t).astype(int)
    if pred.sum() == 0:
        precisions.append(0); recalls.append(0); f1s.append(0)
    else:
        precisions.append(precision_score(y_true, pred, zero_division=0))
        recalls.append(recall_score(y_true, pred, zero_division=0))
        f1s.append(f1_score(y_true, pred, zero_division=0))
    flag_rates.append(pred.mean())

precisions = np.array(precisions)
recalls    = np.array(recalls)
f1s        = np.array(f1s)
flag_rates = np.array(flag_rates)

# Scenario thresholds
t_high = np.percentile(if_scores, 97)   # High precision
t_low  = np.percentile(if_scores, 70)   # High recall
t_opt  = if_best_t                       # Balanced

scenarios = {
    'Scenario A\n(High Threshold)':  (t_high, 'navy',   '⬆ Precision | ⬇ Recall\n"Minimal false alarms"'),
    'Optimal Threshold\n(Max F1)':   (t_opt,  'green',  '⚖ Balanced Trade-off\n"Best overall"'),
    'Scenario B\n(Low Threshold)':   (t_low,  'crimson','⬆ Recall | ⬇ Precision\n"Catch all fraud"'),
}

ax = axes[0]
ax.plot(thresholds, precisions, color=C_IF,   lw=2,   label='Precision')
ax.plot(thresholds, recalls,    color=C_FRAUD, lw=2,   label='Recall')
ax.plot(thresholds, f1s,        color='black', lw=2, ls='--', label='F1-Score')
for label, (t, col, _) in scenarios.items():
    ax.axvline(t, color=col, ls=':', lw=1.5, alpha=0.8)
ax.set_title('Threshold vs Metrics')
ax.set_xlabel('Decision Threshold'); ax.set_ylabel('Score')
ax.legend(fontsize=8.5); ax.set_ylim(0, 1.05)

ax = axes[1]
ax.plot(thresholds, flag_rates*100, color='darkorange', lw=2.2)
for label, (t, col, _) in scenarios.items():
    ax.axvline(t, color=col, ls=':', lw=1.5, alpha=0.8)
ax.set_title('% Transactions Flagged vs Threshold')
ax.set_xlabel('Decision Threshold')
ax.set_ylabel('% Transactions Flagged')

# Scenario cards
ax = axes[2]
ax.axis('off')
ax.set_title('Business Scenario Cards', pad=10)
colors = ['#1565C0', '#2E7D32', '#B71C1C']
y_positions = [0.75, 0.45, 0.13]
for i, (label, (t, col, desc)) in enumerate(scenarios.items()):
    pred = (if_scores >= t).astype(int)
    p  = precision_score(y_true, pred, zero_division=0)
    r  = recall_score(y_true, pred, zero_division=0)
    f1 = f1_score(y_true, pred, zero_division=0)
    fr = pred.mean() * 100
    text = (f'{label.replace(chr(10), " ")}\n'
            f'Prec={p:.2f}  Rec={r:.2f}  F1={f1:.2f}\n'
            f'Flags {fr:.1f}% of transactions\n'
            f'{desc}')
    bbox = FancyBboxPatch((0.02, y_positions[i]-0.05), 0.96, 0.27,
                          boxstyle='round,pad=0.01',
                          facecolor=col, edgecolor='white',
                          alpha=0.85, transform=ax.transAxes)
    ax.add_patch(bbox)
    ax.text(0.5, y_positions[i]+0.08, text,
            transform=ax.transAxes, ha='center', va='center',
            fontsize=8.5, color='white', fontweight='bold',
            linespacing=1.6)

fig3.tight_layout(rect=[0, 0, 1, 0.94])
fig3.savefig('/home/claude/fig3_scenarios.png', dpi=150, bbox_inches='tight')
plt.close(fig3)
print("[Fig 3]  Scenario Analysis saved.")

# ═══════════════════════════════════════════════
# CONSOLE SUMMARY
# ═══════════════════════════════════════════════
print("\n" + "═"*60)
print("  FINAL CLASSIFICATION REPORT — Isolation Forest")
print("═"*60)
print(classification_report(y_true, if_pred_opt,
                             target_names=['Normal', 'Fraud'], digits=3))

print("═"*60)
print("  FINAL CLASSIFICATION REPORT — LOF")
print("═"*60)
print(classification_report(y_true, lof_pred_opt,
                             target_names=['Normal', 'Fraud'], digits=3))

print("\n✅  All figures generated. Pipeline complete.")
