"""
Script rapide pour entraîner les modèles - Projet Éolien Hawaria
================================================================
Version simplifiée qui s'exécute rapidement.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Chemins
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("🌲 ENTRAÎNEMENT RAPIDE - RANDOM FOREST")
print("=" * 60)

# 1. Chargement
print("\n📂 Chargement des données...")
X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0, parse_dates=True)
X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0, parse_dates=True)
y_train = pd.read_csv(DATA_DIR / "y_train.csv", index_col=0, parse_dates=True)['power_kW']
y_test = pd.read_csv(DATA_DIR / "y_test.csv", index_col=0, parse_dates=True)['power_kW']

print(f"   Train: {len(X_train)} | Test: {len(X_test)} | Features: {X_train.shape[1]}")

# 2. Entraînement Random Forest (rapide)
print("\n🚀 Entraînement Random Forest...")
rf = RandomForestRegressor(
    n_estimators=100,  # Réduit pour la vitesse
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("   ✓ Modèle entraîné!")

# 3. Prédictions et métriques
print("\n📊 Évaluation...")
y_pred = rf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 50)
print("📈 RÉSULTATS RANDOM FOREST")
print("=" * 50)
print(f"   MAE:  {mae:.2f} kW")
print(f"   RMSE: {rmse:.2f} kW")
print(f"   R²:   {r2:.4f}")
print("=" * 50)

# 4. Feature Importance
print("\n🏆 Top 10 Features:")
feat_imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
    print(f"   {i:2d}. {feat}: {imp:.4f}")

# 5. Graphique simple
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Prédictions vs Réel
ax1 = axes[0]
ax1.scatter(y_test.values[:500], y_pred[:500], alpha=0.5, s=10)
ax1.plot([0, y_test.max()], [0, y_test.max()], 'r--', lw=2)
ax1.set_xlabel('Réel (kW)')
ax1.set_ylabel('Prédit (kW)')
ax1.set_title(f'Prédictions (R²={r2:.4f})')
ax1.grid(True, alpha=0.3)

# Série temporelle (200 dernières heures)
ax2 = axes[1]
ax2.plot(y_test.values[-200:], label='Réel', alpha=0.8)
ax2.plot(y_pred[-200:], label='Prédit', alpha=0.8)
ax2.set_xlabel('Heures')
ax2.set_ylabel('Puissance (kW)')
ax2.set_title('Dernières 200 heures')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'rf_results_quick.png', dpi=150)
print(f"\n📊 Graphique sauvegardé: {FIGURES_DIR / 'rf_results_quick.png'}")

# 6. Sauvegarde
joblib.dump(rf, MODELS_DIR / 'random_forest_hawaria.pkl')
print(f"💾 Modèle sauvegardé: {MODELS_DIR / 'random_forest_hawaria.pkl'}")

print("\n" + "=" * 60)
print("✅ TERMINÉ!")
print("=" * 60)
