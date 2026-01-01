"""
Comparaison des modèles - Projet Éolien Hawaria
================================================
Ce script compare les performances du Random Forest et du LSTM,
et génère un rapport de comparaison.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')

# TensorFlow
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuration
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")

plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# CHARGEMENT
# ============================================================================

def load_data():
    """Charge les données de test."""
    X_test = pd.read_csv(DATA_DIR / "X_test.csv", index_col=0, parse_dates=True)
    y_test = pd.read_csv(DATA_DIR / "y_test.csv", index_col=0, parse_dates=True)['power_kW']
    X_train = pd.read_csv(DATA_DIR / "X_train.csv", index_col=0, parse_dates=True)
    y_train = pd.read_csv(DATA_DIR / "y_train.csv", index_col=0, parse_dates=True)['power_kW']
    return X_train, X_test, y_train, y_test

def create_sequences(X, y, seq_length=24):
    """Crée des séquences pour le LSTM."""
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

# ============================================================================
# PRÉDICTIONS
# ============================================================================

def get_rf_predictions(X_test, y_test):
    """Obtient les prédictions Random Forest."""
    print("\n🌲 Chargement Random Forest...")
    rf = joblib.load(MODELS_DIR / 'random_forest_hawaria.pkl')
    y_pred_rf = rf.predict(X_test)
    return y_pred_rf, y_test.values

def get_lstm_predictions(X_train, X_test, y_train, y_test, seq_length=24):
    """Obtient les prédictions LSTM."""
    print("\n🧠 Chargement LSTM...")
    lstm = load_model(MODELS_DIR / 'lstm_hawaria.keras')
    
    # Scaling
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))
    
    # Séquences
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, seq_length)
    
    # Prédictions
    y_pred_scaled = lstm.predict(X_test_seq, verbose=0)
    y_pred_lstm = scaler_y.inverse_transform(y_pred_scaled).flatten()
    y_true_lstm = scaler_y.inverse_transform(y_test_seq).flatten()
    
    return y_pred_lstm, y_true_lstm

# ============================================================================
# MÉTRIQUES
# ============================================================================

def calculate_metrics(y_true, y_pred, model_name):
    """Calcule toutes les métriques pour un modèle."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    nrmse = rmse / (y_true.max() - y_true.min()) * 100
    
    return {
        'Model': model_name,
        'MAE (kW)': mae,
        'RMSE (kW)': rmse,
        'NRMSE (%)': nrmse,
        'R²': r2,
        'MAPE (%)': mape
    }

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_comparison(y_true_rf, y_pred_rf, y_true_lstm, y_pred_lstm):
    """Compare les prédictions des deux modèles."""
    
    # Aligner les données (LSTM a moins de points à cause des séquences)
    n_samples = min(len(y_pred_rf), len(y_pred_lstm))
    offset = len(y_pred_rf) - n_samples
    
    y_true_aligned = y_true_rf[offset:offset + n_samples]
    y_pred_rf_aligned = y_pred_rf[offset:offset + n_samples]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Séries temporelles (dernières 200 heures)
    n_show = 200
    ax1 = axes[0, 0]
    ax1.plot(y_true_aligned[-n_show:], label='Réel', alpha=0.8, linewidth=1.5)
    ax1.plot(y_pred_rf_aligned[-n_show:], label='Random Forest', alpha=0.7, linewidth=1)
    ax1.plot(y_pred_lstm[-n_show:], label='LSTM', alpha=0.7, linewidth=1)
    ax1.set_xlabel('Heures')
    ax1.set_ylabel('Puissance (kW)')
    ax1.set_title(f'Comparaison des Prédictions - {n_show} dernières heures')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter RF vs LSTM
    ax2 = axes[0, 1]
    ax2.scatter(y_pred_rf_aligned, y_pred_lstm, alpha=0.3, s=10)
    ax2.plot([0, max(y_pred_rf_aligned.max(), y_pred_lstm.max())], 
             [0, max(y_pred_rf_aligned.max(), y_pred_lstm.max())], 
             'r--', linewidth=2, label='Égalité')
    ax2.set_xlabel('Prédictions RF (kW)')
    ax2.set_ylabel('Prédictions LSTM (kW)')
    ax2.set_title('Random Forest vs LSTM')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distribution des erreurs
    ax3 = axes[1, 0]
    errors_rf = y_pred_rf_aligned - y_true_aligned
    errors_lstm = y_pred_lstm - y_true_lstm
    ax3.hist(errors_rf, bins=50, alpha=0.6, label=f'RF (σ={np.std(errors_rf):.1f})', density=True)
    ax3.hist(errors_lstm, bins=50, alpha=0.6, label=f'LSTM (σ={np.std(errors_lstm):.1f})', density=True)
    ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('Erreur (kW)')
    ax3.set_ylabel('Densité')
    ax3.set_title('Distribution des Erreurs')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Erreur absolue cumulée
    ax4 = axes[1, 1]
    cum_error_rf = np.cumsum(np.abs(errors_rf)) / np.arange(1, len(errors_rf) + 1)
    cum_error_lstm = np.cumsum(np.abs(errors_lstm)) / np.arange(1, len(errors_lstm) + 1)
    ax4.plot(cum_error_rf, label='Random Forest', linewidth=2)
    ax4.plot(cum_error_lstm, label='LSTM', linewidth=2)
    ax4.set_xlabel('Échantillons')
    ax4.set_ylabel('MAE Cumulé (kW)')
    ax4.set_title('Convergence de l\'Erreur')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150)
    plt.show()

def plot_metrics_comparison(metrics_rf, metrics_lstm):
    """Compare les métriques des modèles."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Données pour le graphique
    models = ['Random Forest', 'LSTM']
    
    # 1. MAE et RMSE
    ax1 = axes[0]
    x = np.arange(2)
    width = 0.35
    
    mae_values = [metrics_rf['MAE (kW)'], metrics_lstm['MAE (kW)']]
    rmse_values = [metrics_rf['RMSE (kW)'], metrics_lstm['RMSE (kW)']]
    
    bars1 = ax1.bar(x - width/2, mae_values, width, label='MAE', color='steelblue')
    bars2 = ax1.bar(x + width/2, rmse_values, width, label='RMSE', color='coral')
    
    ax1.set_ylabel('Erreur (kW)')
    ax1.set_title('Comparaison MAE et RMSE')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Ajouter les valeurs sur les barres
    for bar, val in zip(bars1, mae_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.1f}', 
                ha='center', va='bottom', fontsize=10)
    for bar, val in zip(bars2, rmse_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.1f}', 
                ha='center', va='bottom', fontsize=10)
    
    # 2. R² et MAPE
    ax2 = axes[1]
    
    r2_values = [metrics_rf['R²'], metrics_lstm['R²']]
    colors = ['green' if r2 > 0.9 else 'orange' if r2 > 0.7 else 'red' for r2 in r2_values]
    
    bars = ax2.bar(models, r2_values, color=colors, edgecolor='black')
    ax2.set_ylabel('R²')
    ax2.set_title('Comparaison R²')
    ax2.set_ylim(0, 1)
    ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.5, label='Excellent (>0.9)')
    ax2.axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='Bon (>0.7)')
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, r2_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.4f}', 
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'metrics_comparison.png', dpi=150)
    plt.show()

def print_comparison_table(metrics_rf, metrics_lstm):
    """Affiche un tableau de comparaison."""
    print("\n" + "=" * 70)
    print("📊 COMPARAISON DES MODÈLES")
    print("=" * 70)
    
    df = pd.DataFrame([metrics_rf, metrics_lstm])
    df = df.set_index('Model')
    
    print(df.to_string())
    
    print("\n" + "-" * 70)
    
    # Déterminer le meilleur modèle
    best_mae = 'RF' if metrics_rf['MAE (kW)'] < metrics_lstm['MAE (kW)'] else 'LSTM'
    best_r2 = 'RF' if metrics_rf['R²'] > metrics_lstm['R²'] else 'LSTM'
    
    print(f"🏆 Meilleur MAE: {best_mae}")
    print(f"🏆 Meilleur R²: {best_r2}")
    
    # Recommandation
    if best_mae == best_r2:
        winner = "Random Forest" if best_mae == 'RF' else "LSTM"
        print(f"\n✅ RECOMMANDATION: Utiliser {winner}")
    else:
        print("\n⚖️ Les modèles sont comparables - choisir selon le cas d'usage:")
        print("   - RF: Plus rapide, interprétable")
        print("   - LSTM: Meilleur pour les patterns temporels complexes")
    
    print("=" * 70)
    
    # Sauvegarder
    df.to_csv(MODELS_DIR / 'models_comparison.csv')
    
    return df

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("⚖️ COMPARAISON DES MODÈLES - PROJET ÉOLIEN HAWARIA")
    print("=" * 60)
    
    # Vérifier que les modèles existent
    if not (MODELS_DIR / 'random_forest_hawaria.pkl').exists():
        print("\n❌ Modèle Random Forest non trouvé!")
        print("   Lancez d'abord: python random_forest_model.py")
        exit(1)
    
    if not (MODELS_DIR / 'lstm_hawaria.keras').exists():
        print("\n❌ Modèle LSTM non trouvé!")
        print("   Lancez d'abord: python lstm_model.py")
        exit(1)
    
    # 1. Charger les données
    X_train, X_test, y_train, y_test = load_data()
    
    # 2. Prédictions Random Forest
    y_pred_rf, y_true_rf = get_rf_predictions(X_test, y_test)
    metrics_rf = calculate_metrics(y_true_rf, y_pred_rf, 'Random Forest')
    
    # 3. Prédictions LSTM
    y_pred_lstm, y_true_lstm = get_lstm_predictions(X_train, X_test, y_train, y_test)
    metrics_lstm = calculate_metrics(y_true_lstm, y_pred_lstm, 'LSTM')
    
    # 4. Afficher le tableau de comparaison
    comparison_df = print_comparison_table(metrics_rf, metrics_lstm)
    
    # 5. Visualisations
    print("\n📊 Génération des graphiques de comparaison...")
    plot_comparison(y_true_rf, y_pred_rf, y_true_lstm, y_pred_lstm)
    plot_metrics_comparison(metrics_rf, metrics_lstm)
    
    print("\n✅ Comparaison terminée!")
    print(f"   Résultats sauvegardés dans {MODELS_DIR / 'models_comparison.csv'}")
    print(f"   Graphiques sauvegardés dans {FIGURES_DIR}/")
