"""
Modèle LSTM avec PyTorch - Projet Éolien Hawaria
=================================================
Version PyTorch compatible avec Python 3.13
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Configuration
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("figures")
MODELS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Reproductibilité
torch.manual_seed(42)
np.random.seed(42)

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
    
    return X_train, X_test, y_train, y_test

# ============================================================================
# PRÉPARATION DES SÉQUENCES
# ============================================================================

def create_sequences(X, y, seq_length=24):
    """Crée des séquences pour le LSTM."""
    xs, ys = [], []
    for i in range(len(X) - seq_length):
        xs.append(X[i:i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(xs), np.array(ys)

def prepare_data(X_train, X_test, y_train, y_test, seq_length=24, batch_size=64):
    """Prépare les données pour PyTorch."""
    print(f"\n🔄 Préparation des séquences (longueur={seq_length}h)...")
    
    # Scaling
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))
    
    # Séquences
    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, seq_length)
    
    print(f"   X_train_seq: {X_train_seq.shape}")
    print(f"   X_test_seq: {X_test_seq.shape}")
    
    # Conversion en tenseurs
    X_train_t = torch.FloatTensor(X_train_seq)
    y_train_t = torch.FloatTensor(y_train_seq)
    X_test_t = torch.FloatTensor(X_test_seq)
    y_test_t = torch.FloatTensor(y_test_seq)
    
    # DataLoaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, X_test_t, y_test_t, scaler_y, X_train.shape[1]

# ============================================================================
# MODÈLE LSTM
# ============================================================================

class LSTMModel(nn.Module):
    """Modèle LSTM pour la prédiction de puissance éolienne."""
    
    def __init__(self, input_size, hidden_size=100, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM bidirectionnel
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # Couches fully connected
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),  # *2 car bidirectionnel
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Prendre seulement la dernière sortie
        last_output = lstm_out[:, -1, :]
        
        # Fully connected
        out = self.fc(last_output)
        
        return out

# ============================================================================
# ENTRAÎNEMENT
# ============================================================================

def train_model(model, train_loader, test_loader, epochs=50, lr=0.001):
    """Entraîne le modèle LSTM."""
    print(f"\n🚀 Entraînement LSTM ({epochs} epochs)...")
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(test_loader)
        val_losses.append(val_loss)
        
        # Scheduler
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Sauvegarder le meilleur modèle
            torch.save(model.state_dict(), MODELS_DIR / 'lstm_hawaria_best.pth')
        else:
            patience_counter += 1
        
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
        
        if patience_counter >= patience:
            print(f"   Early stopping à l'epoch {epoch+1}")
            break
    
    # Charger le meilleur modèle
    model.load_state_dict(torch.load(MODELS_DIR / 'lstm_hawaria_best.pth', weights_only=True))
    
    return train_losses, val_losses

# ============================================================================
# ÉVALUATION
# ============================================================================

def evaluate_model(model, X_test_t, y_test_t, scaler_y):
    """Évalue le modèle."""
    print("\n📊 Évaluation du modèle...")
    
    model.eval()
    with torch.no_grad():
        X_test_t = X_test_t.to(device)
        y_pred_scaled = model(X_test_t).cpu().numpy()
    
    y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
    y_true = scaler_y.inverse_transform(y_test_t.numpy()).flatten()
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print("\n" + "=" * 50)
    print("📈 RÉSULTATS LSTM (PyTorch)")
    print("=" * 50)
    print(f"   MAE:  {mae:.2f} kW")
    print(f"   RMSE: {rmse:.2f} kW")
    print(f"   R²:   {r2:.4f}")
    print("=" * 50)
    
    return y_true, y_pred, {'mae': mae, 'rmse': rmse, 'r2': r2}

# ============================================================================
# VISUALISATION
# ============================================================================

def plot_results(train_losses, val_losses, y_true, y_pred):
    """Crée les graphiques."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Training curves
    ax1 = axes[0, 0]
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (MSE)')
    ax1.set_title('Courbes d\'entraînement')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(y_true, y_pred, alpha=0.3, s=10)
    ax2.plot([0, y_true.max()], [0, y_true.max()], 'r--', lw=2)
    ax2.set_xlabel('Réel (kW)')
    ax2.set_ylabel('Prédit (kW)')
    ax2.set_title('Prédictions vs Réalité')
    ax2.grid(True, alpha=0.3)
    
    # 3. Time series (last 200 hours)
    ax3 = axes[1, 0]
    ax3.plot(y_true[-200:], label='Réel', alpha=0.8)
    ax3.plot(y_pred[-200:], label='Prédit', alpha=0.8)
    ax3.set_xlabel('Heures')
    ax3.set_ylabel('Puissance (kW)')
    ax3.set_title('Dernières 200 heures')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Error distribution
    ax4 = axes[1, 1]
    errors = y_pred - y_true
    ax4.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax4.axvline(x=0, color='r', linestyle='--', lw=2)
    ax4.set_xlabel('Erreur (kW)')
    ax4.set_ylabel('Fréquence')
    ax4.set_title(f'Distribution des erreurs (μ={np.mean(errors):.1f}, σ={np.std(errors):.1f})')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'lstm_results.png', dpi=150)
    print(f"\n📊 Graphique sauvegardé: {FIGURES_DIR / 'lstm_results.png'}")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧠 MODÈLE LSTM (PyTorch) - PROJET ÉOLIEN HAWARIA")
    print("=" * 60)
    
    # Configuration
    SEQ_LENGTH = 24
    HIDDEN_SIZE = 64
    NUM_LAYERS = 2
    EPOCHS = 30
    BATCH_SIZE = 64
    
    # 1. Charger les données
    try:
        X_train, X_test, y_train, y_test = load_data()
    except FileNotFoundError:
        print("\n❌ Fichiers non trouvés! Lancez d'abord: python preparation_donnees.py")
        exit(1)
    
    # 2. Préparer les données
    train_loader, test_loader, X_test_t, y_test_t, scaler_y, n_features = \
        prepare_data(X_train, X_test, y_train, y_test, SEQ_LENGTH, BATCH_SIZE)
    
    # 3. Créer le modèle
    print(f"\n🏗️  Création du modèle LSTM (features={n_features}, hidden={HIDDEN_SIZE})...")
    model = LSTMModel(
        input_size=n_features,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=0.2
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Paramètres: {total_params:,}")
    
    # 4. Entraîner
    train_losses, val_losses = train_model(model, train_loader, test_loader, EPOCHS)
    
    # 5. Évaluer
    y_true, y_pred, metrics = evaluate_model(model, X_test_t, y_test_t, scaler_y)
    
    # 6. Visualiser
    plot_results(train_losses, val_losses, y_true, y_pred)
    
    # 7. Sauvegarder
    torch.save(model.state_dict(), MODELS_DIR / 'lstm_hawaria.pth')
    print(f"\n💾 Modèle sauvegardé: {MODELS_DIR / 'lstm_hawaria.pth'}")
    
    # Sauvegarder les métriques
    pd.DataFrame([metrics]).to_csv(MODELS_DIR / 'lstm_metrics.csv', index=False)
    
    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT LSTM TERMINÉ!")
    print("=" * 60)
