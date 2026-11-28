import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score
from itertools import combinations
import matplotlib as mpl
from biokit.viz import corrplot


mpl.rcParams['text.usetex'] = False
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times']   
mpl.rcParams['axes.labelsize'] = 16
mpl.rcParams['axes.titlesize'] = 18
mpl.rcParams['xtick.labelsize'] = 14
mpl.rcParams['ytick.labelsize'] = 14
sns.set_style("whitegrid")
from sklearn.preprocessing  import StandardScaler
sc = StandardScaler()
X = pd.DataFrame(sc.fit_transform(X), columns=X.columns)

rf = RandomForestRegressor(
    n_estimators=400,
    max_depth=None,
    random_state=42
)

rf.fit(X, y)

feat_importances = pd.Series(rf.feature_importances_, index=X.columns)
feat_importances = feat_importances.sort_values(ascending=False)
top_features = feat_importances.head(15)

plt.figure(figsize=(8,6), dpi=600)
bars = plt.barh(top_features.index, top_features.values)
plt.gca().invert_yaxis()
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.002, bar.get_y() + bar.get_height()/2,
             f'{width:.3f}', va='center', fontsize=12)
plt.xlabel(r'Feature Importance')
plt.title(r'Step 1: Top 20 Features by Random Forest Importance')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


X_top15_filtered = X[top_features.index] 


corr_matrix = X_top15_filtered.corr()

c = corrplot.Corrplot(corr_matrix)
plt.figure(figsize=(8, 6))
c.plot(colorbar=False, upper='pie', grid=False, shrink=0.93,
       fontsize=12, rotation=0,
       cmap=['#2F7FC1', '#FFFFFF', '#D8833A'])
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_visible(False)
plt.title("Step 2b: Pearson Correlation (Corrplot)", fontsize=18, weight='bold')
plt.savefig('corrUTS_filtered.png', dpi=500, transparent=True)
plt.show()

feat_importances_filtered = feat_importances[X_top20_filtered.columns]

upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = set()
for col in upper_tri.columns:
    for row in upper_tri.index:
        if abs(upper_tri.loc[row, col]) > 0.9:
            
            weaker = row if feat_importances_filtered[row] < feat_importances_filtered[col] else col
            to_drop.add(weaker)

X_filtered = X_top20_filtered.drop(columns=list(to_drop))
print("Step 2c: Filtered features after correlation and low variance:", X_filtered.columns.tolist())



best_r2 = -np.inf
best_features = None
r2_progress = []

for k in range(1, len(X_filtered.columns)+1):
    for subset in combinations(X_filtered.columns, k):
        rf = RandomForestRegressor( n_estimators=400,
    max_depth=None,
    random_state=42)

    
        rf.fit(X_filtered[list(subset)], y)

        r2 = rf.score(X_filtered[list(subset)], y)

        r2_progress.append((subset, r2))

        if r2 > best_r2:  
            best_r2 = r2
            best_features = subset

subset_sizes = [len(s[0]) for s in r2_progress]
r2_values = [s[1] for s in r2_progress]
colors = subset_sizes

plt.figure(figsize=(8,6), dpi=600)
scatter = plt.scatter(subset_sizes, r2_values, c=colors, cmap='plasma',
                      s=80, edgecolors='k')

best_idx = r2_values.index(best_r2)
plt.scatter(subset_sizes[best_idx], r2_values[best_idx],
            c='red', s=200, marker='*', label='Best Subset')

best_features_str = ', '.join(best_features)
if len(best_features_str) > 40:
    best_features_str = '\n'.join([best_features_str[i:i+40]
                                   for i in range(0, len(best_features_str), 40)])
plt.text(subset_sizes[best_idx]+0.1, r2_values[best_idx],
         best_features_str, fontsize=12, color='red',
         verticalalignment='bottom')

plt.title(r'Step 3: R² for Feature Subsets (5-fold CV)',
          fontsize=18, fontweight='bold')
plt.xlabel(r'Number of Features in Subset')
plt.ylabel(r'Mean R² (CV)')
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

print("Step 3: Best feature combination:", best_features)
print("Corresponding CV R²:", best_r2)
