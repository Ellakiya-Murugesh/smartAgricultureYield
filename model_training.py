"""
Smart Agriculture Crop Prediction & Yield Optimization System
=============================================================
Models:
  1. Decision Tree Classifier  -> Crop prediction
  2. Support Vector Machine    -> Crop classification
  3. K-Means Clustering        -> Feature enhancement
  4. Locally Weighted Regression (LWR) -> Yield prediction
"""

import os, sys, warnings, pickle, time
import numpy as np
import pandas as pd
import matplotlib
#graph backend
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
# stylish graph using heatmap
import seaborn as sns 

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.linear_model import LinearRegression
#avoiding warning
warnings.filterwarnings('ignore')

DATASET_PATH = 'Crop_recommendation.csv'
MODEL_PATH   = 'model.pkl'
N_CLUSTERS   = 5
RANDOM_STATE = 42
TEST_SIZE    = 0.2

os.makedirs('static/images', exist_ok=True)

print("=" * 65)
print("  SMART AGRICULTURE - ML MODEL TRAINING SYSTEM")
print("=" * 65)

# ─────────────────────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────
print("\n[1/7] Loading & preprocessing dataset ...")
df = pd.read_csv(DATASET_PATH)
df.dropna(inplace=True)

# The Kaggle dataset has 'label' instead of 'crop', and lowercase names.
# We will title-case them to match our UI and CROP_INFO dictionary.
if 'label' in df.columns:
    df['crop'] = df['label'].str.title()

# We synthetically map a likely soil type to each crop so we don't break the UI
soil_map = {
    'Rice': 'Clay', 'Maize': 'Loam', 'Jute': 'Clay', 'Cotton': 'Black Soil',
    'Coconut': 'Sandy Loam', 'Papaya': 'Loam', 'Orange': 'Loam',
    'Apple': 'Loam', 'Muskmelon': 'Sandy Loam', 'Watermelon': 'Sandy Loam',
    'Grapes': 'Loam', 'Mango': 'Loam', 'Banana': 'Clay',
    'Pomegranate': 'Loam', 'Lentil': 'Loam', 'Blackgram': 'Loam',
    'Mungbean': 'Loam', 'Mothbeans': 'Sandy Loam',
    'Pigeonpeas': 'Loam', 'Kidneybeans': 'Loam', 'Chickpea': 'Loam',
    'Coffee': 'Loam'
}
if 'soil_type' not in df.columns:
    df['soil_type'] = df['crop'].map(soil_map).fillna('Loam')

# Generate random land_area to keep the UI yield feature working
if 'land_area' not in df.columns:
    df['land_area'] = np.random.RandomState(42).uniform(1, 50, len(df))

print(f"      Rows: {len(df)}  |  Crops: {df['crop'].nunique()}")

# Encode categoricals
soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()
df['soil_encoded'] = soil_encoder.fit_transform(df['soil_type'])
df['crop_encoded'] = crop_encoder.fit_transform(df['crop'])

soil_classes = list(soil_encoder.classes_)
crop_classes = list(crop_encoder.classes_)

# Add a realistic yield signal correlated with crop & conditions
# (yield ~ base_yield_for_crop + small noise, so LWR can learn it)
base_yield_map = {
    'Banana':2.5,'Coconut':3.2,'Coffee':1.8,'Cotton':2.1,
    'Groundnut':2.4,'Maize':3.5,'Mango':4.0,'Rice':3.8,
    'Soybean':2.8,'Sugarcane':6.5,'Tomato':4.5,'Wheat':3.2
}
df['base_yield'] = df['crop'].map(base_yield_map).fillna(3.0)
df['yield_tonnes_per_ha'] = (
    df['base_yield']
    + 0.3 * (df['ph'] - 6.5)
    + 0.005 * df['rainfall']
    - 0.02 * (df['temperature'] - 25).abs()
    + np.random.RandomState(42).normal(0, 0.3, len(df))
).clip(0.5, 9.0)

CLASS_FEATURES = ['soil_encoded', 'ph', 'rainfall', 'temperature', 'humidity']
REG_FEATURES   = ['soil_encoded', 'ph', 'rainfall', 'temperature', 'humidity', 'land_area', 'crop_encoded']

X_class = df[CLASS_FEATURES].values
y_class = df['crop_encoded'].values
X_reg   = df[REG_FEATURES].values
y_reg   = df['yield_tonnes_per_ha'].values

scaler_class = StandardScaler()
scaler_reg   = StandardScaler()
X_class_sc   = scaler_class.fit_transform(X_class)
X_reg_sc     = scaler_reg.fit_transform(X_reg)

Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
    X_class_sc, y_class, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_class)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    X_reg_sc, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE)

print(f"      Train: {len(Xc_tr)}  |  Test: {len(Xc_te)}")

# ─────────────────────────────────────────────────────────────
# 2. K-MEANS CLUSTERING
# ─────────────────────────────────────────────────────────────
print("\n[2/7] K-Means Clustering (feature enhancement) ...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
kmeans.fit(X_class_sc)
cluster_labels = kmeans.labels_

Xc_tr_km = np.column_stack([Xc_tr, kmeans.predict(Xc_tr)])
Xc_te_km = np.column_stack([Xc_te, kmeans.predict(Xc_te)])

counts = dict(zip(*np.unique(cluster_labels, return_counts=True)))
print(f"      {N_CLUSTERS} clusters formed  |  sizes: {list(counts.values())}")

# Cluster plots
colors = ['#6366f1', '#22d3ee', '#f59e0b', '#10b981', '#f43f5e']
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0f172a')
for ax in axes:
    ax.set_facecolor('#1e293b')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')

cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
axes[0].bar([f'Cluster {i}' for i in cluster_counts.index],
            cluster_counts.values, color=colors[:N_CLUSTERS], edgecolor='white', linewidth=0.5)
axes[0].set_title('K-Means Cluster Distribution', color='white', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Count', color='white')
axes[0].tick_params(colors='white')

axes[1].scatter(df['ph'], df['rainfall'],
                c=[colors[c] for c in cluster_labels], alpha=0.6, s=18)
axes[1].set_title('pH vs Rainfall by Cluster', color='white', fontsize=13, fontweight='bold')
axes[1].set_xlabel('pH', color='white')
axes[1].set_ylabel('Rainfall (mm)', color='white')
axes[1].tick_params(colors='white')
patches = [mpatches.Patch(color=colors[i], label=f'Cluster {i}') for i in range(N_CLUSTERS)]
axes[1].legend(handles=patches, facecolor='#1e293b', labelcolor='white', fontsize=8)

plt.tight_layout()
plt.savefig('static/images/cluster_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("      Saved: static/images/cluster_analysis.png")

# ─────────────────────────────────────────────────────────────
# 3. DECISION TREE
# ─────────────────────────────────────────────────────────────
print("\n[3/7] Training Decision Tree Classifier ...")
t0 = time.time()
dt_model = DecisionTreeClassifier(
    max_depth=15, min_samples_split=4, min_samples_leaf=2,
    criterion='gini', random_state=RANDOM_STATE
)
dt_model.fit(Xc_tr_km, yc_tr)
dt_pred  = dt_model.predict(Xc_te_km)
dt_acc   = accuracy_score(yc_te, dt_pred)
dt_time  = time.time() - t0
print(f"      Accuracy : {dt_acc*100:.2f}%   Time: {dt_time:.3f}s")

# ─────────────────────────────────────────────────────────────
# 4. SVM smart separation 
# ─────────────────────────────────────────────────────────────
print("\n[4/7] Training SVM Classifier ...")
t0 = time.time()
svm_model = SVC(kernel='rbf', C=15, gamma='scale', probability=True, random_state=RANDOM_STATE)
svm_model.fit(Xc_tr_km, yc_tr)
svm_pred  = svm_model.predict(Xc_te_km)
svm_acc   = accuracy_score(yc_te, svm_pred)
svm_time  = time.time() - t0
print(f"      Accuracy : {svm_acc*100:.2f}%   Time: {svm_time:.3f}s")

# ─────────────────────────────────────────────────────────────
# 5. LOCALLY WEIGHTED REGRESSION (LWR)
# ─────────────────────────────────────────────────────────────
print("\n[5/7] Training Locally Weighted Regression (LWR) ...")

class LocallyWeightedRegression:
    """LWR: per-query Gaussian-weighted least squares."""
    def __init__(self, tau=1.0):
        self.tau = tau
        #training data storing
        self.X_tr = None
        self.y_tr = None

    def fit(self, X, y):
        self.X_tr = np.asarray(X, dtype=float)
        self.y_tr = np.asarray(y, dtype=float)
        return self

    def _predict_one(self, x):
        diff    = self.X_tr - x
        dist_sq = np.sum(diff ** 2, axis=1)
        w       = np.exp(-dist_sq / (2 * self.tau ** 2))
        # Threshold very small weights to keep numerics stable
        w       = np.maximum(w, 1e-8)
        W       = np.diag(w)
        X_b     = np.column_stack([np.ones(len(self.X_tr)), self.X_tr])
        x_b     = np.hstack([[1.0], x])
        A = X_b.T @ W @ X_b
        b = X_b.T @ W @ self.y_tr
        try:
            theta = np.linalg.solve(A + 1e-6 * np.eye(A.shape[0]), b)
        except np.linalg.LinAlgError:
            theta = np.linalg.pinv(A) @ b
        return float(x_b @ theta)

    def predict(self, X):
        return np.array([self._predict_one(xi) for xi in np.asarray(X)])

TRAIN_SAMPLE = 400
TEST_SAMPLE  = 100
rng = np.random.RandomState(42)
idx_tr = rng.choice(len(Xr_tr), min(TRAIN_SAMPLE, len(Xr_tr)), replace=False)
idx_te = rng.choice(len(Xr_te), min(TEST_SAMPLE,  len(Xr_te)), replace=False)
Xr_tr_s, yr_tr_s = Xr_tr[idx_tr], yr_tr[idx_tr]
Xr_te_s, yr_te_s = Xr_te[idx_te], yr_te[idx_te]

t0 = time.time()
lwr_model = LocallyWeightedRegression(tau=1.2)
lwr_model.fit(Xr_tr_s, yr_tr_s)
lwr_pred = lwr_model.predict(Xr_te_s)
lwr_time = time.time() - t0

lwr_mae  = mean_absolute_error(yr_te_s, lwr_pred)
lwr_mse  = mean_squared_error(yr_te_s, lwr_pred)
lwr_rmse = float(np.sqrt(lwr_mse))
lwr_r2   = float(r2_score(yr_te_s, lwr_pred))

# Linear Regression baseline for comparison
lr_ref = LinearRegression().fit(Xr_tr, yr_tr)
lr_r2  = float(r2_score(yr_te, lr_ref.predict(Xr_te)))

print(f"      MAE : {lwr_mae:.4f}")
print(f"      MSE : {lwr_mse:.4f}")
print(f"      RMSE: {lwr_rmse:.4f}")
print(f"      R2  : {lwr_r2:.4f}   (LR baseline R2: {lr_r2:.4f})")
print(f"      Time: {lwr_time:.2f}s")

# Normalised accuracy-equiv for ranking
lwr_acc_equiv = max(0.0, float(lwr_r2))

# ─────────────────────────────────────────────────────────────
# 6. MODEL COMPARISON & BEST MODEL SELECTION
# ─────────────────────────────────────────────────────────────
print("\n[6/7] Model Comparison ...")

sep = "-" * 65
print("\n" + sep)
print(f"  {'MODEL':<20} {'TYPE':<16} {'ACCURACY':>10}  {'EXTRA':>14}")
print(sep)

results = [
    ('Decision Tree', 'Classification', dt_acc,         f"Depth:{dt_model.get_depth()}"),
    ('SVM (RBF)',     'Classification', svm_acc,         f"C=15 gamma=scale"),
    ('K-Means',       'Clustering',     None,            f"{N_CLUSTERS} clusters"),
    ('LWR',           'Regression',     lwr_acc_equiv,   f"R2={lwr_r2:.4f}"),
]
for name, typ, acc, extra in results:
    acc_str = f"{acc*100:.2f}%" if acc is not None else "N/A (unsupervised)"
    print(f"  {name:<20} {typ:<16} {acc_str:>10}  {extra:>14}")
print(sep)

# Best supervised model (classification models rank by accuracy; LWR by r2)
supervised = [(n, a) for n, t, a, _ in results if a is not None]
best_name, best_acc = max(supervised, key=lambda x: x[1])
print(f"\n  >>> The best model is [{best_name}] with accuracy {best_acc*100:.2f}% <<<\n")

# ─────────────────────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────────────────────

# --- Accuracy comparison bar chart ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#0f172a')
fig.suptitle('Smart Agriculture - Model Performance Comparison',
             color='white', fontsize=15, fontweight='bold')
for ax in axes:
    ax.set_facecolor('#1e293b')
    for s in ax.spines.values(): s.set_edgecolor('#334155')

clf_names = ['Decision Tree', 'SVM (RBF)']
clf_accs  = [dt_acc * 100, svm_acc * 100]
bar_clrs  = ['#6366f1', '#22d3ee']
bars = axes[0].bar(clf_names, clf_accs, color=bar_clrs, edgecolor='white', linewidth=0.6, width=0.4)
for bar, val in zip(bars, clf_accs):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.2f}%', ha='center', va='bottom', color='white', fontweight='bold', fontsize=11)
axes[0].set_ylim(0, 110)
axes[0].set_title('Classification Accuracy (%)', color='white', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Accuracy (%)', color='white')
axes[0].tick_params(colors='white')

metric_names  = ['MAE', 'MSE', 'RMSE', 'R2']
metric_vals   = [lwr_mae, lwr_mse, lwr_rmse, max(0, lwr_r2)]
metric_colors = ['#f59e0b', '#f43f5e', '#10b981', '#a78bfa']
bars2 = axes[1].bar(metric_names, metric_vals, color=metric_colors, edgecolor='white', linewidth=0.6, width=0.45)
for bar, val in zip(bars2, metric_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{val:.3f}', ha='center', va='bottom', color='white', fontweight='bold', fontsize=10)
axes[1].set_title('LWR Regression Metrics', color='white', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Score', color='white')
axes[1].tick_params(colors='white')

plt.tight_layout()
plt.savefig('static/images/model_comparison.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("      Saved: static/images/model_comparison.png")

# --- Confusion matrix ---
best_pred = dt_pred if 'Decision Tree' in best_name else svm_pred
cm = confusion_matrix(yc_te, best_pred)
fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=crop_classes, yticklabels=crop_classes,
            ax=ax, linewidths=0.4, linecolor='#334155',
            cbar_kws={'shrink': 0.8})
ax.set_title(f'Confusion Matrix - {best_name}', color='white', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted', color='white', fontsize=11)
ax.set_ylabel('Actual',    color='white', fontsize=11)
ax.tick_params(colors='white')
plt.xticks(rotation=45, ha='right', color='white')
plt.yticks(rotation=0, color='white')
plt.tight_layout()
plt.savefig('static/images/confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("      Saved: static/images/confusion_matrix.png")

# --- LWR: Actual vs Predicted scatter ---
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor('#0f172a')
ax.set_facecolor('#1e293b')
for s in ax.spines.values(): s.set_edgecolor('#334155')
ax.scatter(yr_te_s, lwr_pred, color='#22d3ee', alpha=0.7, s=30, label='LWR predictions')
mn = min(yr_te_s.min(), lwr_pred.min()) - 0.2
mx = max(yr_te_s.max(), lwr_pred.max()) + 0.2
ax.plot([mn, mx], [mn, mx], color='#f43f5e', linewidth=1.5, linestyle='--', label='Perfect fit')
ax.set_title(f'LWR - Actual vs Predicted Yield  (R2={lwr_r2:.3f})',
             color='white', fontsize=12, fontweight='bold')
ax.set_xlabel('Actual Yield (t/ha)', color='white')
ax.set_ylabel('Predicted Yield (t/ha)', color='white')
ax.tick_params(colors='white')
ax.legend(facecolor='#1e293b', labelcolor='white', fontsize=9)
plt.tight_layout()
plt.savefig('static/images/lwr_actual_vs_pred.png', dpi=150, bbox_inches='tight', facecolor='#0f172a')
plt.close()
print("      Saved: static/images/lwr_actual_vs_pred.png")

# ─────────────────────────────────────────────────────────────
# 7. SAVE BEST MODEL
# ─────────────────────────────────────────────────────────────
print(f"\n[7/7] Saving best model ({best_name}) ...")

model_bundle = {
    'best_model_name': best_name,
    'best_accuracy':   round(best_acc * 100, 2),
    'classifier':      dt_model if 'Decision Tree' in best_name else svm_model,
    'scaler_class':    scaler_class,
    'soil_encoder':    soil_encoder,
    'crop_encoder':    crop_encoder,
    'kmeans':          kmeans,
    # LWR
    'lwr_X':           Xr_tr_s,
    'lwr_y':           yr_tr_s,
    'lwr_tau':         1.2,
    'scaler_reg':      scaler_reg,
    'lr_ref':          lr_ref,
    # metadata
    'crop_classes':    crop_classes,
    'soil_classes':    soil_classes,
    'class_features':  CLASS_FEATURES,
    'reg_features':    REG_FEATURES,
    'n_clusters':      N_CLUSTERS,
    'all_results': {
        'Decision Tree': {
            'accuracy': round(dt_acc  * 100, 2),
            'type': 'Classification', 'time': round(dt_time,  3)},
        'SVM': {
            'accuracy': round(svm_acc * 100, 2),
            'type': 'Classification', 'time': round(svm_time, 3)},
        'K-Means': {
            'clusters': N_CLUSTERS,
            'type': 'Clustering', 'note': 'Feature Enhancement'},
        'LWR': {
            'mae':  round(lwr_mae,  4), 'mse':  round(lwr_mse,  4),
            'rmse': round(lwr_rmse, 4), 'r2':   round(lwr_r2,   4),
            'type': 'Regression',        'time': round(lwr_time, 3)},
    }
}

with open(MODEL_PATH, 'wb') as f:
    pickle.dump(model_bundle, f)
print(f"      '{MODEL_PATH}' saved  ({os.path.getsize(MODEL_PATH)//1024} KB)")

# ─── Final banner ───
print("\n" + "=" * 65)
print("  TRAINING COMPLETE - FINAL RESULTS")
print("=" * 65)
print(f"  Decision Tree  Accuracy : {dt_acc*100:.2f}%")
print(f"  SVM (RBF)      Accuracy : {svm_acc*100:.2f}%")
print(f"  K-Means        Clusters : {N_CLUSTERS} (feature enhancement)")
print(f"  LWR            R2 Score : {lwr_r2:.4f}   RMSE: {lwr_rmse:.4f}")
print("-" * 65)
print(f"  The best model is [{best_name}] with accuracy {best_acc*100:.2f}%")
print("=" * 65)
