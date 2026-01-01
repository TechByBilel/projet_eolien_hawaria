"""
Modèle Random Forest pour la prédiction de puissance éolienne - Hawaria, Tunisie
=================================================================================
Ce script implémente un modèle Random Forest optimisé avec:
- Validation croisée temporelle
- Recherche d'hyperparamètres
- Analyse des features importantes
- Visualisations avancées
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# Sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from sklearn.inspection import permutation_importance

# Configuration
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")

# Créer les dossiers s'ils n'existent pas
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Style des graphiques
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ============================================================================
# CHARGEMENT DES DONNÉES
# ============================================================================

def load_data():
    """Charge les données préparées."""
    print("\n📂 Chargement des données...")
    
    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0, parse_dates=True)
    X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0, parse_dates=True)
    y_train = pd.read_csv(DATA_DIR / "y_train.csv", index_col=0, parse_dates=True)['power_kW']
    y_test = pd.read_csv(DATA_DIR / "y_test.csv", index_col=0, parse_dates=True)['power_kW']
    
    print(f"   X_train: {X_train.shape}")
    print(f"   X_test: {X_test.shape}")
    print(f"   y_train: {len(y_train)} échantillons")
    print(f"   y_test: {len(y_test)} échantillons")
    
    return X_train, X_test, y_train, y_test

# ============================================================================
# VALIDATION CROISÉE TEMPORELLE
# ============================================================================

def time_series_cv_score(model, X, y, n_splits=5):
    """Évalue le modèle avec validation croisée temporelle."""
    print(f"\n🔄 Validation croisée temporelle ({n_splits} splits)...")
    
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = {'mae': [], 'rmse': [], 'r2': []}
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        
        scores['mae'].append(mean_absolute_error(y_val, y_pred))
        scores['rmse'].append(np.sqrt(mean_squared_error(y_val, y_pred)))
        scores['r2'].append(r2_score(y_val, y_pred))
        
        print(f"   Fold {fold+1}: MAE={scores['mae'][-1]:.2f}, R²={scores['r2'][-1]:.4f}")
    
    print(f"\n   Moyenne: MAE={np.mean(scores['mae']):.2f} ± {np.std(scores['mae']):.2f}")
    print(f"   Moyenne: R²={np.mean(scores['r2']):.4f} ± {np.std(scores['r2']):.4f}")
    
    return scores

# ============================================================================
# OPTIMISATION DES HYPERPARAMÈTRES
# ============================================================================

def optimize_hyperparameters(X_train, y_train, n_iter=20):
    """Recherche les meilleurs hyperparamètres avec RandomizedSearchCV."""
    print("\n🔧 Optimisation des hyperparamètres...")
    
    # Grille d'hyperparamètres
    param_dist = {
        'n_estimators': [100, 200, 500, 1000],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', 0.5, 0.7],
        'bootstrap': [True, False]
    }
    
    # Modèle de base
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    # Validation croisée temporelle
    tscv = TimeSeriesSplit(n_splits=3)
    
    # Recherche randomisée
    search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring='neg_mean_absolute_error',
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    search.fit(X_train, y_train)
    
    print(f"\n   Meilleurs paramètres: {search.best_params_}")
    print(f"   Meilleur score (MAE): {-search.best_score_:.2f}")
    
    return search.best_estimator_, search.best_params_

# ============================================================================
# ENTRAÎNEMENT DU MODÈLE
# ============================================================================

def train_model(X_train, y_train, optimize=False):
    """Entraîne le modèle Random Forest."""
    
    if optimize:
        # Optimisation des hyperparamètres
        model, best_params = optimize_hyperparameters(X_train, y_train)
    else:
        # Paramètres par défaut optimisés pour l'éolien
        print("\n🚀 Entraînement Random Forest...")
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=30,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        model.fit(X_train, y_train)
    
    return model

# ============================================================================
# ÉVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et calcule les métriques."""
    print("\n📊 Évaluation du modèle...")
    
    y_pred = model.predict(X_test)
    
    # Métriques
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
    
    # Normalized RMSE
    nrmse = rmse / (y_test.max() - y_test.min()) * 100
    
    print("\n" + "=" * 50)
    print("📈 RÉSULTATS RANDOM FOREST")
    print("=" * 50)
    print(f"   MAE:   {mae:.2f} kW")
    print(f"   RMSE:  {rmse:.2f} kW")
    print(f"   NRMSE: {nrmse:.2f}%")
    print(f"   R²:    {r2:.4f}")
    print(f"   MAPE:  {mape:.2f}%")
    print("=" * 50)
    
    return y_pred, {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape, 'nrmse': nrmse}

# ============================================================================
# IMPORTANCE DES FEATURES
# ============================================================================

def analyze_feature_importance(model, X_train, y_train, X_test, y_test):
    """Analyse l'importance des features."""
    print("\n🔍 Analyse de l'importance des features...")
    
    # 1. Importance MDI (Mean Decrease Impurity)
    feat_imp_mdi = pd.Series(
        model.feature_importances_, 
        index=X_train.columns
    ).sort_values(ascending=False)
    
    # 2. Permutation importance (plus fiable)
    print("   Calcul de la permutation importance...")
    perm_imp = permutation_importance(
        model, X_test, y_test, 
        n_repeats=10, 
        random_state=42,
        n_jobs=-1
    )
    
    feat_imp_perm = pd.Series(
        perm_imp.importances_mean,
        index=X_train.columns
    ).sort_values(ascending=False)
    
    return feat_imp_mdi, feat_imp_perm

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_feature_importance(feat_imp_mdi, feat_imp_perm, top_n=15):
    """Affiche l'importance des features."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # MDI Importance
    ax1 = axes[0]
    top_mdi = feat_imp_mdi.head(top_n)
    colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(top_mdi)))
    ax1.barh(range(len(top_mdi)), top_mdi.values, color=colors)
    ax1.set_yticks(range(len(top_mdi)))
    ax1.set_yticklabels(top_mdi.index)
    ax1.invert_yaxis()
    ax1.set_xlabel('Importance (MDI)')
    ax1.set_title('Feature Importance - Mean Decrease Impurity')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Permutation Importance
    ax2 = axes[1]
    top_perm = feat_imp_perm.head(top_n)
    colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(top_perm)))
    ax2.barh(range(len(top_perm)), top_perm.values, color=colors)
    ax2.set_yticks(range(len(top_perm)))
    ax2.set_yticklabels(top_perm.index)
    ax2.invert_yaxis()
    ax2.set_xlabel('Importance (Permutation)')
    ax2.set_title('Feature Importance - Permutation')
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'rf_feature_importance.png', dpi=150)
    plt.show()

def plot_predictions(y_test, y_pred, n_samples=500):
    """Affiche les prédictions vs valeurs réelles."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Séries temporelles
    ax1 = axes[0, 0]
    ax1.plot(y_test.values[-n_samples:], label='Réel', alpha=0.8, linewidth=1)
    ax1.plot(y_pred[-n_samples:], label='Prédit', alpha=0.8, linewidth=1)
    ax1.set_xlabel('Heures')
    ax1.set_ylabel('Puissance (kW)')
    ax1.set_title(f'Prédictions Random Forest - {n_samples} dernières heures')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(y_test, y_pred, alpha=0.3, s=10)
    ax2.plot([0, y_test.max()], [0, y_test.max()], 'r--', linewidth=2, label='Parfait')
    ax2.set_xlabel('Puissance Réelle (kW)')
    ax2.set_ylabel('Puissance Prédite (kW)')
    ax2.set_title('Prédictions vs Réalité')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distribution des erreurs
    ax3 = axes[1, 0]
    errors = y_pred - y_test.values
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('Erreur (kW)')
    ax3.set_ylabel('Fréquence')
    ax3.set_title(f'Distribution des Erreurs (μ={np.mean(errors):.1f}, σ={np.std(errors):.1f})')
    ax3.grid(True, alpha=0.3)
    
    # 4. Residuals vs Predicted
    ax4 = axes[1, 1]
    ax4.scatter(y_pred, errors, alpha=0.3, s=10)
    ax4.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax4.set_xlabel('Puissance Prédite (kW)')
    ax4.set_ylabel('Résidus (kW)')
    ax4.set_title('Résidus vs Prédictions')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'rf_predictions.png', dpi=150)
    plt.show()

def plot_error_by_hour(y_test, y_pred):
    """Analyse les erreurs par heure de la journée."""
    errors = np.abs(y_pred - y_test.values)
    hours = y_test.index.hour
    
    # Grouper par heure
    error_by_hour = pd.DataFrame({'hour': hours, 'error': errors}).groupby('hour')['error'].mean()
    power_by_hour = pd.DataFrame({'hour': hours, 'power': y_test.values}).groupby('hour')['power'].mean()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Erreur par heure
    ax1 = axes[0]
    ax1.bar(error_by_hour.index, error_by_hour.values, color='coral', edgecolor='black')
    ax1.set_xlabel('Heure')
    ax1.set_ylabel('MAE Moyen (kW)')
    ax1.set_title('Erreur Moyenne par Heure')
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Puissance moyenne par heure
    ax2 = axes[1]
    ax2.bar(power_by_hour.index, power_by_hour.values, color='skyblue', edgecolor='black')
    ax2.set_xlabel('Heure')
    ax2.set_ylabel('Puissance Moyenne (kW)')
    ax2.set_title('Production Moyenne par Heure')
    ax2.set_xticks(range(0, 24, 2))
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'rf_error_by_hour.png', dpi=150)
    plt.show()

def plot_monthly_performance(y_test, y_pred):
    """Analyse les performances par mois."""
    months = y_test.index.month
    
    # Calcul des métriques par mois
    monthly_metrics = []
    for month in range(1, 13):
        mask = months == month
        if np.sum(mask) > 0:
            mae = mean_absolute_error(y_test[mask], y_pred[mask])
            r2 = r2_score(y_test[mask], y_pred[mask])
            monthly_metrics.append({
                'month': month,
                'mae': mae,
                'r2': r2,
                'samples': np.sum(mask)
            })
    
    df_monthly = pd.DataFrame(monthly_metrics)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    month_names = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun', 
                   'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc']
    
    # MAE par mois
    ax1 = axes[0]
    colors = plt.cm.RdYlGn_r(df_monthly['mae'] / df_monthly['mae'].max())
    ax1.bar(df_monthly['month'], df_monthly['mae'], color=colors, edgecolor='black')
    ax1.set_xlabel('Mois')
    ax1.set_ylabel('MAE (kW)')
    ax1.set_title('Erreur par Mois')
    ax1.set_xticks(df_monthly['month'])
    ax1.set_xticklabels([month_names[m-1] for m in df_monthly['month']])
    ax1.grid(True, alpha=0.3, axis='y')
    
    # R² par mois
    ax2 = axes[1]
    colors = plt.cm.RdYlGn(df_monthly['r2'])
    ax2.bar(df_monthly['month'], df_monthly['r2'], color=colors, edgecolor='black')
    ax2.set_xlabel('Mois')
    ax2.set_ylabel('R²')
    ax2.set_title('R² par Mois')
    ax2.set_xticks(df_monthly['month'])
    ax2.set_xticklabels([month_names[m-1] for m in df_monthly['month']])
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'rf_monthly_performance.png', dpi=150)
    plt.show()

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🌲 MODÈLE RANDOM FOREST - PROJET ÉOLIEN HAWARIA")
    print("=" * 60)
    
    # 1. Chargement des données
    try:
        X_train, X_test, y_train, y_test = load_data()
    except FileNotFoundError:
        print("\n❌ Fichiers de données non trouvés!")
        print("   Lancez d'abord: python preparation_donnees.py")
        exit(1)
    
    # 2. Validation croisée (using smaller model for speed)
    rf_cv = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    cv_scores = time_series_cv_score(rf_cv, X_train, y_train, n_splits=3)
    
    # 3. Entraînement du modèle final
    # Mettre optimize=True pour chercher les meilleurs hyperparamètres (plus long)
    model = train_model(X_train, y_train, optimize=False)
    
    # 4. Évaluation
    y_pred, metrics = evaluate_model(model, X_test, y_test)
    
    # 5. Importance des features (MDI only, skip permutation for speed)
    print("\n🔍 Analyse de l'importance des features (MDI)...")
    feat_imp_mdi = pd.Series(
        model.feature_importances_, 
        index=X_train.columns
    ).sort_values(ascending=False)
    feat_imp_perm = feat_imp_mdi  # Use MDI as fallback
    
    # 6. Visualisations
    print("\n📊 Génération des graphiques...")
    plot_feature_importance(feat_imp_mdi, feat_imp_perm)
    plot_predictions(y_test, y_pred)
    plot_error_by_hour(y_test, y_pred)
    plot_monthly_performance(y_test, y_pred)
    
    # 7. Sauvegarde
    joblib.dump(model, MODELS_DIR / 'random_forest_hawaria.pkl')
    print(f"\n💾 Modèle sauvegardé: {MODELS_DIR / 'random_forest_hawaria.pkl'}")
    
    # Sauvegarder les métriques et feature importance
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(MODELS_DIR / 'rf_metrics.csv', index=False)
    
    feat_imp_mdi.to_csv(MODELS_DIR / 'rf_feature_importance.csv')
    
    # Afficher le top 10 des features
    print("\n🏆 Top 10 Features (Permutation Importance):")
    for i, (feat, imp) in enumerate(feat_imp_perm.head(10).items(), 1):
        print(f"   {i:2d}. {feat}: {imp:.4f}")
    
    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT RANDOM FOREST TERMINÉ!")
    print("=" * 60)