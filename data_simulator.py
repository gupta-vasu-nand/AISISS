# data_simulator.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_simulated_data(days=30, freq_minutes=60, n_zones=3):
    start = datetime.utcnow() - timedelta(days=days)
    timestamps = pd.date_range(start=start, periods=int(days*24*60/freq_minutes), freq=f'{freq_minutes}min')

    records = []
    crops = ["Wheat", "Corn", "Rice"]

    for zone_id in range(1, n_zones+1):
        base_moisture = np.random.uniform(0.18, 0.30)
        for ts in timestamps:
            temp = np.random.normal(28, 4)  # °C
            humidity = np.random.normal(60, 10)  # %
            # moisture dynamic: decays, sometimes irrigated
            irrigation_event = 1 if np.random.rand() < 0.03 else 0

            base_moisture = base_moisture - np.random.uniform(0.001, 0.004)  # evapotranspiration
            if irrigation_event == 1:
                base_moisture += np.random.uniform(0.04, 0.09)

            base_moisture = max(0.05, min(base_moisture, 0.50))

            records.append({
                "zone_id": zone_id,
                "timestamp": ts,
                "soil_moisture": round(base_moisture, 4),
                "temperature": round(temp, 2),
                "humidity": round(humidity, 2),
                "irrigation_event": irrigation_event,
                "crop_type": crops[(zone_id-1) % len(crops)]
            })

    df = pd.DataFrame(records)
    return df

if __name__ == "__main__":
    df = generate_simulated_data(days=30, freq_minutes=60, n_zones=3)
    df.to_csv("data/simulated_data.csv", index=False)
    print("Simulated data saved to data/simulated_data.csv")
