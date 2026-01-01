"""
Modèle LSTM pour la prédiction de puissance éolienne - Hawaria, Tunisie
=======================================================================
Ce script implémente un modèle LSTM (Long Short-Term Memory) pour prédire
la puissance éolienne en utilisant des séquences temporelles.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Sklearn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuration
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")

# Créer les dossiers s'ils n'existent pas
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Reproductibilité
np.random.seed(42)
tf.random.set_seed(42)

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
    print(f"   y_train: {y_train.shape}")
    print(f"   y_test: {y_test.shape}")
    
    return X_train, X_test, y_train, y_test

# ============================================================================
# PRÉPARATION DES SÉQUENCES
# ============================================================================

def create_sequences(X, y, seq_length=24):
    """
    Crée des séquences pour le LSTM.
    
    Args:
        X: Features (array)
        y: Target (array)
        seq_length: Longueur de la séquence (heures de mémoire)
    
    Returns:
        X_seq: Séquences de features (n_samples, seq_length, n_features)
        y_seq: Targets correspondantes
    """
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def prepare_lstm_data(X_train, X_test, y_train, y_test, seq_length=24):
    """Prépare les données pour le LSTM avec scaling et séquences."""
    print(f"\n🔄 Préparation des séquences (longueur={seq_length}h)...")
    
    # Scaling des features
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))
    
    # Création des séquences
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, seq_length)
    
    print(f"   X_train_seq: {X_train_seq.shape}")
    print(f"   X_test_seq: {X_test_seq.shape}")
    
    return X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler_X, scaler_y

# ============================================================================
# CONSTRUCTION DU MODÈLE
# ============================================================================

def build_lstm_model(seq_length, n_features, units=100, dropout=0.2):
    """
    Construit un modèle LSTM amélioré.
    
    Architecture:
    - 2 couches LSTM bidirectionnelles
    - Batch normalization
    - Dropout pour la régularisation
    - Dense layers avec activation ReLU
    """
    print("\n🏗️  Construction du modèle LSTM...")
    
    model = Sequential([
        # Première couche LSTM bidirectionnelle
        Bidirectional(
            LSTM(units, return_sequences=True, kernel_regularizer='l2'),
            input_shape=(seq_length, n_features)
        ),
        BatchNormalization(),
        Dropout(dropout),
        
        # Deuxième couche LSTM
        Bidirectional(LSTM(units // 2, return_sequences=False)),
        BatchNormalization(),
        Dropout(dropout),
        
        # Couches denses
        Dense(64, activation='relu'),
        Dropout(dropout / 2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    # Optimiseur avec learning rate adaptatif
    optimizer = Adam(learning_rate=0.001)
    
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae']
    )
    
    model.summary()
    
    return model

def build_simple_lstm(seq_length, n_features):
    """Version simple du LSTM pour comparaison."""
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(seq_length, n_features)),
        Dropout(0.2),
        LSTM(100, return_sequences=False),
        Dropout(0.2),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# ============================================================================
# ENTRAÎNEMENT
# ============================================================================

def train_model(model, X_train, y_train, X_val, y_val, epochs=200, batch_size=32):
    """Entraîne le modèle avec callbacks avancés."""
    print("\n🚀 Entraînement du modèle...")
    
    callbacks = [
        # Arrêt anticipé si pas d'amélioration
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        # Réduction du learning rate si plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Sauvegarde du meilleur modèle
        ModelCheckpoint(
            MODELS_DIR / 'lstm_hawaria_best.keras',
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# ============================================================================
# ÉVALUATION
# ============================================================================

def evaluate_model(model, X_test, y_test, scaler_y):
    """Évalue le modèle et calcule les métriques."""
    print("\n📊 Évaluation du modèle...")
    
    # Prédictions
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    # Inverse transform
    y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
    y_true = scaler_y.inverse_transform(y_test).flatten()
    
    # Métriques
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    
    # Normalized RMSE (par rapport à la puissance max)
    nrmse = rmse / (y_true.max() - y_true.min()) * 100
    
    print("\n" + "=" * 50)
    print("📈 RÉSULTATS LSTM")
    print("=" * 50)
    print(f"   MAE:   {mae:.2f} kW")
    print(f"   RMSE:  {rmse:.2f} kW")
    print(f"   NRMSE: {nrmse:.2f}%")
    print(f"   R²:    {r2:.4f}")
    print(f"   MAPE:  {mape:.2f}%")
    print("=" * 50)
    
    return y_true, y_pred, {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape, 'nrmse': nrmse}

# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_training_history(history):
    """Affiche les courbes de loss pendant l'entraînement."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].set_title('Courbe de Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Train MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].set_title('Courbe MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'lstm_training_history.png', dpi=150)
    plt.show()

def plot_predictions(y_true, y_pred, n_samples=500):
    """Affiche les prédictions vs valeurs réelles."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # 1. Séries temporelles (n derniers échantillons)
    ax1 = axes[0, 0]
    ax1.plot(y_true[-n_samples:], label='Réel', alpha=0.8, linewidth=1)
    ax1.plot(y_pred[-n_samples:], label='Prédit', alpha=0.8, linewidth=1)
    ax1.set_xlabel('Heures')
    ax1.set_ylabel('Puissance (kW)')
    ax1.set_title(f'Prédictions LSTM - {n_samples} dernières heures')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(y_true, y_pred, alpha=0.3, s=10)
    ax2.plot([0, y_true.max()], [0, y_true.max()], 'r--', linewidth=2, label='Parfait')
    ax2.set_xlabel('Puissance Réelle (kW)')
    ax2.set_ylabel('Puissance Prédite (kW)')
    ax2.set_title('Prédictions vs Réalité')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Distribution des erreurs
    ax3 = axes[1, 0]
    errors = y_pred - y_true
    ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('Erreur (kW)')
    ax3.set_ylabel('Fréquence')
    ax3.set_title(f'Distribution des Erreurs (μ={np.mean(errors):.1f}, σ={np.std(errors):.1f})')
    ax3.grid(True, alpha=0.3)
    
    # 4. Erreurs par niveau de puissance
    ax4 = axes[1, 1]
    abs_errors = np.abs(errors)
    bins = np.percentile(y_true, np.linspace(0, 100, 11))
    bin_indices = np.digitize(y_true, bins)
    
    error_by_bin = []
    bin_labels = []
    for i in range(1, len(bins)):
        mask = bin_indices == i
        if np.sum(mask) > 0:
            error_by_bin.append(np.mean(abs_errors[mask]))
            bin_labels.append(f'{bins[i-1]:.0f}-{bins[i]:.0f}')
    
    ax4.bar(range(len(error_by_bin)), error_by_bin, color='steelblue', edgecolor='black')
    ax4.set_xticks(range(len(bin_labels)))
    ax4.set_xticklabels(bin_labels, rotation=45, ha='right')
    ax4.set_xlabel('Plage de Puissance (kW)')
    ax4.set_ylabel('MAE Moyen (kW)')
    ax4.set_title('Erreur par Niveau de Puissance')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'lstm_predictions.png', dpi=150)
    plt.show()

def plot_weekly_comparison(y_true, y_pred):
    """Affiche une comparaison sur une semaine."""
    # Prendre une semaine au milieu du test set
    week_hours = 24 * 7
    start = len(y_true) // 2
    end = start + week_hours
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    hours = range(week_hours)
    ax.fill_between(hours, y_true[start:end], alpha=0.3, label='Réel')
    ax.plot(hours, y_pred[start:end], 'r-', linewidth=1.5, label='Prédit LSTM')
    
    # Marquer les jours
    for day in range(7):
        ax.axvline(x=day*24, color='gray', linestyle=':', alpha=0.5)
    
    ax.set_xlabel('Heures')
    ax.set_ylabel('Puissance (kW)')
    ax.set_title('Comparaison sur une semaine')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'lstm_weekly_comparison.png', dpi=150)
    plt.show()

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧠 MODÈLE LSTM - PROJET ÉOLIEN HAWARIA")
    print("=" * 60)
    
    # Configuration
    SEQ_LENGTH = 24  # 24 heures de mémoire
    EPOCHS = 200
    BATCH_SIZE = 32
    
    # 1. Chargement des données
    try:
        X_train, X_test, y_train, y_test = load_data()
    except FileNotFoundError:
        print("\n❌ Fichiers de données non trouvés!")
        print("   Lancez d'abord: python preparation_donnees.py")
        exit(1)
    
    # 2. Préparation des séquences
    X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler_X, scaler_y = \
        prepare_lstm_data(X_train, X_test, y_train, y_test, SEQ_LENGTH)
    
    # 3. Construction du modèle
    n_features = X_train.shape[1]
    model = build_lstm_model(SEQ_LENGTH, n_features, units=100, dropout=0.2)
    
    # 4. Entraînement
    history = train_model(
        model, 
        X_train_seq, y_train_seq,
        X_test_seq, y_test_seq,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # 5. Évaluation
    y_true, y_pred, metrics = evaluate_model(model, X_test_seq, y_test_seq, scaler_y)
    
    # 6. Visualisations
    print("\n📊 Génération des graphiques...")
    plot_training_history(history)
    plot_predictions(y_true, y_pred)
    plot_weekly_comparison(y_true, y_pred)
    
    # 7. Sauvegarde finale
    model.save(MODELS_DIR / 'lstm_hawaria.keras')
    print(f"\n💾 Modèle sauvegardé: {MODELS_DIR / 'lstm_hawaria.keras'}")
    
    # Sauvegarder les métriques
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(MODELS_DIR / 'lstm_metrics.csv', index=False)
    
    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT LSTM TERMINÉ!")
    print("=" * 60)