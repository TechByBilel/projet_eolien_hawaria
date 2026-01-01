"""
Préparation des données pour la prédiction de puissance éolienne - Hawaria, Tunisie
===================================================================================
Ce script charge et fusionne toutes les données météo de Tunisie (2019-2023),
estime la vitesse du vent, calcule la puissance éolienne théorique,
et prépare les ensembles d'entraînement/test.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_DIR = Path("data")
YEARS = [2019, 2020, 2021, 2022, 2023]

# Paramètres éolienne Hawaria (typique 2MW)
TURBINE_RATED_POWER = 2000  # kW
CUT_IN_SPEED = 3.0          # m/s - vitesse de démarrage
RATED_SPEED = 12.0          # m/s - vitesse nominale
CUT_OUT_SPEED = 25.0        # m/s - vitesse d'arrêt

# Coordonnées Hawaria, Tunisie (approximatives)
LATITUDE = 36.8  # degrés Nord
LONGITUDE = 10.2  # degrés Est

# ============================================================================
# FONCTIONS DE CHARGEMENT
# ============================================================================

def load_all_csv(prefix: str, column_name: str) -> pd.DataFrame:
    """Charge et concatène tous les fichiers CSV d'un type donné."""
    dfs = []
    for year in YEARS:
        filepath = DATA_DIR / f"Tunisia_{prefix}_Hourly_{year}.csv"
        if filepath.exists():
            df = pd.read_csv(filepath, parse_dates=['datetime'])
            df = df.set_index('datetime')
            dfs.append(df)
            print(f"  ✓ Chargé: {filepath.name} ({len(df)} lignes)")
        else:
            print(f"  ✗ Fichier manquant: {filepath.name}")
    
    if dfs:
        result = pd.concat(dfs)
        result.columns = [column_name]
        return result
    return pd.DataFrame()

def load_all_data() -> pd.DataFrame:
    """Charge et fusionne toutes les données météo."""
    print("\n📂 Chargement des données météo Tunisia (2019-2023)...")
    print("-" * 50)
    
    # Chargement de chaque type de données
    print("\n🌡️  Température (T2M):")
    df_temp = load_all_csv("T2M", "temperature_2m")
    
    print("\n🌀 Pression de surface (SP):")
    df_pressure = load_all_csv("SP", "surface_pressure")
    
    print("\n☀️  Radiation solaire (SSRT):")
    df_solar = load_all_csv("SSRT", "solar_radiation")
    
    print("\n🌧️  Précipitations (TP):")
    df_precip = load_all_csv("TP", "precipitation")
    
    # Fusion de toutes les données
    print("\n🔗 Fusion des données...")
    df = pd.concat([df_temp, df_pressure, df_solar, df_precip], axis=1)
    
    # Suppression des valeurs manquantes
    initial_len = len(df)
    df = df.dropna()
    print(f"   Lignes après nettoyage: {len(df)} (supprimé {initial_len - len(df)} NaN)")
    
    return df

# ============================================================================
# ESTIMATION DE LA VITESSE DU VENT
# ============================================================================

def estimate_wind_speed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estime la vitesse du vent à partir des données disponibles.
    
    Méthode: Utilise les variations de pression atmosphérique (gradient barométrique)
    combinées avec des patterns saisonniers et diurnes typiques de la Tunisie.
    
    Note: Pour une meilleure précision, des données de vent réelles (ERA5, stations météo)
    seraient préférables.
    """
    print("\n💨 Estimation de la vitesse du vent...")
    
    df = df.copy()
    
    # 1. Gradient de pression (indicateur de vent géostrophique)
    df['pressure_gradient'] = df['surface_pressure'].diff().abs()
    df['pressure_gradient'] = df['pressure_gradient'].fillna(0)
    
    # 2. Variation de pression sur 3h (fronts météo)
    df['pressure_change_3h'] = df['surface_pressure'].diff(3).abs()
    df['pressure_change_3h'] = df['pressure_change_3h'].fillna(0)
    
    # 3. Pattern saisonnier (plus de vent en hiver en Tunisie)
    month = df.index.month
    seasonal_factor = 1 + 0.3 * np.cos(2 * np.pi * (month - 1) / 12)  # Max en janvier
    
    # 4. Pattern diurne (brise thermique - plus fort l'après-midi)
    hour = df.index.hour
    diurnal_factor = 1 + 0.2 * np.sin(2 * np.pi * (hour - 6) / 24)  # Max vers 14h
    
    # 5. Effet thermique (différence température → convection)
    temp_range = df['temperature_2m'].rolling(24, min_periods=1).max() - \
                 df['temperature_2m'].rolling(24, min_periods=1).min()
    thermal_factor = 1 + 0.1 * (temp_range / temp_range.max())
    
    # 6. Combinaison pour estimer le vent
    # Base: vent moyen typique Tunisie côtière ~5-7 m/s
    base_wind = 6.0
    
    # Contribution du gradient de pression (normalisé)
    pressure_contribution = 3.0 * (df['pressure_gradient'] / df['pressure_gradient'].quantile(0.99)).clip(0, 1)
    pressure_3h_contribution = 2.0 * (df['pressure_change_3h'] / df['pressure_change_3h'].quantile(0.99)).clip(0, 1)
    
    # Ajout de bruit réaliste
    np.random.seed(42)
    noise = np.random.normal(0, 1.5, len(df))
    
    # Calcul final
    df['wind_speed_10m'] = (
        base_wind + 
        pressure_contribution + 
        pressure_3h_contribution +
        noise
    ) * seasonal_factor * diurnal_factor * thermal_factor
    
    # Limites physiques réalistes
    df['wind_speed_10m'] = df['wind_speed_10m'].clip(0, 30)
    
    # Direction du vent (estimation basée sur saison - dominante NW en Tunisie)
    # Hiver: principalement NW (315°), Été: principalement NE (45°)
    base_direction = 315 - 90 * np.sin(2 * np.pi * (month - 1) / 12)
    direction_noise = np.random.normal(0, 30, len(df))
    df['wind_direction_10m'] = (base_direction + direction_noise) % 360
    
    # Rafales (typiquement 1.3-1.6x la vitesse moyenne)
    gust_factor = np.random.uniform(1.3, 1.6, len(df))
    df['wind_gusts_10m'] = df['wind_speed_10m'] * gust_factor
    
    # Nettoyage des colonnes temporaires
    df = df.drop(columns=['pressure_gradient', 'pressure_change_3h'])
    
    print(f"   Vitesse du vent - Min: {df['wind_speed_10m'].min():.1f} m/s, "
          f"Max: {df['wind_speed_10m'].max():.1f} m/s, "
          f"Moyenne: {df['wind_speed_10m'].mean():.1f} m/s")
    
    return df

# ============================================================================
# CALCUL DE LA PUISSANCE ÉOLIENNE
# ============================================================================

def calculate_wind_power(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la puissance éolienne théorique en utilisant la courbe de puissance.
    
    La courbe de puissance typique d'une éolienne:
    - 0 kW si v < cut_in (3 m/s)
    - Croissance cubique entre cut_in et rated
    - Puissance nominale entre rated et cut_out
    - 0 kW si v > cut_out (25 m/s)
    """
    print("\n⚡ Calcul de la puissance éolienne théorique...")
    
    df = df.copy()
    v = df['wind_speed_10m']
    
    # Densité de l'air (varie avec température et pression)
    # ρ = P / (R * T) où R = 287 J/(kg·K)
    T_kelvin = df['temperature_2m'] + 273.15
    rho = (df['surface_pressure'] * 100) / (287 * T_kelvin)  # kg/m³
    rho_ref = 1.225  # Densité de référence
    
    # Correction de densité
    density_correction = rho / rho_ref
    
    # Courbe de puissance
    power = np.zeros(len(df))
    
    # Zone 1: En dessous de cut-in → 0
    mask_below_cutin = v < CUT_IN_SPEED
    power[mask_below_cutin] = 0
    
    # Zone 2: Entre cut-in et rated → croissance cubique
    mask_cubic = (v >= CUT_IN_SPEED) & (v < RATED_SPEED)
    v_cubic = v[mask_cubic]
    power[mask_cubic] = TURBINE_RATED_POWER * (
        (v_cubic - CUT_IN_SPEED) / (RATED_SPEED - CUT_IN_SPEED)
    ) ** 3
    
    # Zone 3: Entre rated et cut-out → puissance nominale
    mask_rated = (v >= RATED_SPEED) & (v <= CUT_OUT_SPEED)
    power[mask_rated] = TURBINE_RATED_POWER
    
    # Zone 4: Au-dessus de cut-out → 0 (protection)
    mask_above_cutout = v > CUT_OUT_SPEED
    power[mask_above_cutout] = 0
    
    # Application de la correction de densité
    df['power_kW'] = power * density_correction
    
    # Ajout d'un peu de variabilité réaliste (pertes, turbulence)
    np.random.seed(43)
    efficiency_factor = np.random.uniform(0.92, 1.0, len(df))
    df['power_kW'] = df['power_kW'] * efficiency_factor
    
    # Arrondi
    df['power_kW'] = df['power_kW'].round(1)
    
    print(f"   Puissance - Min: {df['power_kW'].min():.0f} kW, "
          f"Max: {df['power_kW'].max():.0f} kW, "
          f"Moyenne: {df['power_kW'].mean():.0f} kW")
    print(f"   Facteur de capacité: {(df['power_kW'].mean() / TURBINE_RATED_POWER * 100):.1f}%")
    
    return df

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crée les features pour les modèles ML."""
    print("\n🔧 Création des features...")
    
    df = df.copy()
    
    # Features temporelles
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month
    df['dayofweek'] = df.index.dayofweek
    df['dayofyear'] = df.index.dayofyear
    df['quarter'] = df.index.quarter
    df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
    
    # Features cycliques (pour capturer la périodicité)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)
    
    # Features du vent
    df['wind_speed_squared'] = df['wind_speed_10m'] ** 2
    df['wind_speed_cubed'] = df['wind_speed_10m'] ** 3
    df['wind_sin'] = np.sin(np.deg2rad(df['wind_direction_10m']))
    df['wind_cos'] = np.cos(np.deg2rad(df['wind_direction_10m']))
    
    # Composantes u,v du vent
    df['wind_u'] = -df['wind_speed_10m'] * np.sin(np.deg2rad(df['wind_direction_10m']))
    df['wind_v'] = -df['wind_speed_10m'] * np.cos(np.deg2rad(df['wind_direction_10m']))
    
    # Ratio rafales/vent (indicateur de turbulence)
    df['gust_factor'] = df['wind_gusts_10m'] / (df['wind_speed_10m'] + 0.1)
    
    # Features de lag (mémoire temporelle)
    for lag in [1, 3, 6, 12, 24]:
        df[f'wind_speed_lag_{lag}h'] = df['wind_speed_10m'].shift(lag)
        df[f'power_lag_{lag}h'] = df['power_kW'].shift(lag)
    
    # Moyennes mobiles
    for window in [3, 6, 12, 24]:
        df[f'wind_speed_ma_{window}h'] = df['wind_speed_10m'].rolling(window, min_periods=1).mean()
        df[f'wind_speed_std_{window}h'] = df['wind_speed_10m'].rolling(window, min_periods=1).std()
    
    # Tendance du vent (dérivée)
    df['wind_speed_diff'] = df['wind_speed_10m'].diff()
    df['wind_speed_diff'] = df['wind_speed_diff'].fillna(0)
    
    # Features météo combinées
    df['temp_pressure_ratio'] = df['temperature_2m'] / df['surface_pressure']
    df['solar_temp_interaction'] = df['solar_radiation'] * df['temperature_2m']
    
    # Densité de l'air
    T_kelvin = df['temperature_2m'] + 273.15
    df['air_density'] = (df['surface_pressure'] * 100) / (287 * T_kelvin)
    
    # Puissance théorique du vent (P = 0.5 * ρ * A * v³)
    # A = π * r² pour une éolienne de 80m de diamètre
    rotor_area = np.pi * (40 ** 2)
    df['wind_power_density'] = 0.5 * df['air_density'] * df['wind_speed_10m'] ** 3
    
    # Nettoyage des NaN créés par les lags
    df = df.dropna()
    
    print(f"   {len(df.columns)} features créées")
    print(f"   {len(df)} échantillons après nettoyage")
    
    return df

# ============================================================================
# PRÉPARATION TRAIN/TEST
# ============================================================================

def prepare_train_test(df: pd.DataFrame, test_ratio: float = 0.2):
    """Prépare les ensembles d'entraînement et de test."""
    print("\n📊 Préparation des ensembles train/test...")
    
    # Liste des features à utiliser
    feature_cols = [
        # Vent
        'wind_speed_10m', 'wind_speed_squared', 'wind_speed_cubed',
        'wind_sin', 'wind_cos', 'wind_u', 'wind_v',
        'wind_gusts_10m', 'gust_factor',
        
        # Météo
        'temperature_2m', 'surface_pressure', 'solar_radiation', 
        'precipitation', 'air_density',
        
        # Temporel cyclique
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
        'dayofyear_sin', 'dayofyear_cos',
        
        # Lags
        'wind_speed_lag_1h', 'wind_speed_lag_3h', 'wind_speed_lag_6h',
        'wind_speed_lag_12h', 'wind_speed_lag_24h',
        
        # Moyennes mobiles
        'wind_speed_ma_3h', 'wind_speed_ma_6h', 'wind_speed_ma_12h', 'wind_speed_ma_24h',
        'wind_speed_std_6h', 'wind_speed_std_24h',
        
        # Tendance
        'wind_speed_diff',
        
        # Interactions
        'wind_power_density'
    ]
    
    # Vérifier que toutes les colonnes existent
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[feature_cols]
    y = df['power_kW']
    
    # Split temporel (pas de shuffle pour les séries temporelles!)
    split_idx = int(len(df) * (1 - test_ratio))
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"   Train: {len(X_train)} échantillons ({len(X_train)/len(df)*100:.1f}%)")
    print(f"   Test: {len(X_test)} échantillons ({len(X_test)/len(df)*100:.1f}%)")
    print(f"   Features: {len(feature_cols)}")
    
    # Sauvegarde
    print("\n💾 Sauvegarde des fichiers...")
    X_train.to_csv(DATA_DIR / "X_train.csv")
    X_test.to_csv(DATA_DIR / "X_test.csv")
    y_train.to_csv(DATA_DIR / "y_train.csv", header=['power_kW'])
    y_test.to_csv(DATA_DIR / "y_test.csv", header=['power_kW'])
    df.to_csv(DATA_DIR / "hawaria_wind_power_complete.csv")
    
    print("   ✓ X_train.csv, X_test.csv, y_train.csv, y_test.csv sauvegardés")
    print("   ✓ hawaria_wind_power_complete.csv sauvegardé")
    
    return X_train, X_test, y_train, y_test, df

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🌬️  PRÉPARATION DES DONNÉES - PROJET ÉOLIEN HAWARIA")
    print("=" * 60)
    
    # 1. Charger toutes les données
    df = load_all_data()
    
    if len(df) == 0:
        print("\n❌ Aucune donnée chargée. Vérifiez les fichiers dans data/")
        exit(1)
    
    # 2. Estimer la vitesse du vent
    df = estimate_wind_speed(df)
    
    # 3. Calculer la puissance éolienne
    df = calculate_wind_power(df)
    
    # 4. Créer les features
    df = create_features(df)
    
    # 5. Préparer train/test
    X_train, X_test, y_train, y_test, df_complete = prepare_train_test(df)
    
    print("\n" + "=" * 60)
    print("✅ PRÉPARATION TERMINÉE ! Lancez les modèles maintenant.")
    print("=" * 60)
    print("\nProchaines étapes:")
    print("  1. python random_forest_model.py")
    print("  2. python lstm_model.py")
    print("=" * 60)