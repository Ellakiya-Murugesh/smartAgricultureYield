"""
Generate a realistic agriculture dataset for crop prediction.
"""
import pandas as pd
import numpy as np

np.random.seed(42)

# Define crops and their optimal conditions
crop_conditions = {
    'Rice':       {'ph': (5.5, 7.0), 'rainfall': (150, 300), 'temp': (20, 35), 'humidity': (70, 90), 'soil': ['Clay', 'Loam']},
    'Wheat':      {'ph': (6.0, 7.5), 'rainfall': (50, 150),  'temp': (12, 25), 'humidity': (40, 70), 'soil': ['Loam', 'Sandy Loam']},
    'Maize':      {'ph': (5.8, 7.0), 'rainfall': (60, 150),  'temp': (18, 32), 'humidity': (50, 80), 'soil': ['Loam', 'Sandy Loam', 'Clay']},
    'Sugarcane':  {'ph': (6.0, 8.0), 'rainfall': (100, 200), 'temp': (25, 38), 'humidity': (65, 90), 'soil': ['Clay', 'Loam']},
    'Cotton':     {'ph': (6.0, 8.0), 'rainfall': (50, 100),  'temp': (25, 35), 'humidity': (40, 70), 'soil': ['Sandy Loam', 'Clay']},
    'Soybean':    {'ph': (6.0, 7.0), 'rainfall': (60, 120),  'temp': (20, 30), 'humidity': (60, 80), 'soil': ['Loam', 'Sandy Loam']},
    'Groundnut':  {'ph': (5.5, 7.0), 'rainfall': (50, 130),  'temp': (25, 35), 'humidity': (50, 75), 'soil': ['Sandy Loam', 'Loam']},
    'Tomato':     {'ph': (5.5, 7.0), 'rainfall': (40, 80),   'temp': (18, 28), 'humidity': (55, 80), 'soil': ['Loam', 'Sandy Loam']},
    'Banana':     {'ph': (5.5, 7.0), 'rainfall': (100, 200), 'temp': (25, 35), 'humidity': (70, 90), 'soil': ['Clay', 'Loam']},
    'Coffee':     {'ph': (5.0, 6.5), 'rainfall': (150, 250), 'temp': (15, 25), 'humidity': (65, 85), 'soil': ['Loam', 'Clay']},
    'Mango':      {'ph': (5.5, 7.5), 'rainfall': (75, 200),  'temp': (24, 38), 'humidity': (50, 80), 'soil': ['Loam', 'Sandy Loam', 'Clay']},
    'Coconut':    {'ph': (5.0, 8.0), 'rainfall': (100, 300), 'temp': (27, 35), 'humidity': (70, 90), 'soil': ['Sandy Loam', 'Loam']},
}

soil_types = ['Clay', 'Loam', 'Sandy Loam', 'Silt', 'Black Soil']
rows = []
samples_per_crop = 200

for crop, cond in crop_conditions.items():
    for _ in range(samples_per_crop):
        ph = round(np.random.uniform(*cond['ph']) + np.random.normal(0, 0.15), 2)
        ph = np.clip(ph, 4.0, 9.0)

        rainfall = round(np.random.uniform(*cond['rainfall']) + np.random.normal(0, 8), 2)
        rainfall = max(10, rainfall)

        temp = round(np.random.uniform(*cond['temp']) + np.random.normal(0, 1.5), 2)
        humidity = round(np.random.uniform(*cond['humidity']) + np.random.normal(0, 3), 2)
        humidity = np.clip(humidity, 10, 100)

        soil = np.random.choice(cond['soil'])
        land_area = round(np.random.uniform(1, 50), 2)

        # Yield: synthetic realistic value (tonnes/hectare)
        base_yield = np.random.uniform(2, 8)
        yield_val = round(base_yield * (1 + 0.05 * np.random.randn()), 2)
        yield_val = max(0.5, yield_val)

        rows.append({
            'soil_type': soil,
            'ph': ph,
            'rainfall': rainfall,
            'temperature': temp,
            'humidity': humidity,
            'land_area': land_area,
            'yield_tonnes_per_ha': yield_val,
            'crop': crop
        })

# Add some random noise rows with other soil types
for _ in range(100):
    crop = np.random.choice(list(crop_conditions.keys()))
    cond = crop_conditions[crop]
    rows.append({
        'soil_type': np.random.choice(soil_types),
        'ph': round(np.random.uniform(4.5, 8.5), 2),
        'rainfall': round(np.random.uniform(30, 350), 2),
        'temperature': round(np.random.uniform(10, 40), 2),
        'humidity': round(np.random.uniform(20, 95), 2),
        'land_area': round(np.random.uniform(1, 50), 2),
        'yield_tonnes_per_ha': round(np.random.uniform(0.5, 9), 2),
        'crop': crop
    })

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv('dataset.csv', index=False)
print(f"[OK] Dataset created: {len(df)} rows, {df['crop'].nunique()} crops")
print(df.head())
print(df['crop'].value_counts())
