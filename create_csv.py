import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Création de 1000 lignes horaires (tu peux changer le nombre)
n_hours = 1000
start_date = datetime(2024, 1, 1)

dates = [start_date + timedelta(hours=i) for i in range(n_hours)]

# Données réalistes
wind_speed = np.random.normal(12, 4, n_hours).clip(0, 25)  # moyenne 12 km/h
wind_direction = np.random.uniform(0, 360, n_hours)
gusts = wind_speed + np.random.normal(3, 2, n_hours).clip(0)
temp = np.random.normal(18, 5, n_hours)
pressure = np.random.normal(1015, 5, n_hours)

# Puissance éolienne simple (v^3)
power = np.where(wind_speed > 3, wind_speed**3 * 0.1, 0)
power = np.where(wind_speed > 12, 2000, power)  # palier à 2 MW

df = pd.DataFrame({
    'datetime': dates,
    'wind_speed_10m': wind_speed.round(1),
    'wind_direction_10m': wind_direction.round(1),
    'wind_gusts_10m': gusts.round(1),
    'temperature_2m': temp.round(1),
    'surface_pressure': pressure.round(1),
    'power_kW': power.round(0)
})

df.to_csv("data/hawaria_wind_power_2024_hourly.csv", index=False)
print("CSV créé avec", n_hours, "lignes dans data/hawaria_wind_power_2024_hourly.csv")
