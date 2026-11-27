
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

SAMPLING_RATE = 1000  # Samples per second
DURATION = 10         # Total duration in seconds
ROTATION_FREQ = 30    # Motor rotation frequency (Hz)

np.random.seed(42)

# ==========================================
# 2. GENERATE TIME DATA
# ==========================================

total_samples = SAMPLING_RATE * DURATION

time = np.arange(total_samples) / SAMPLING_RATE

# ==========================================
# 3. GENERATE NORMAL VIBRATION
# ==========================================

normal_signal = (
    0.3 * np.sin(2 * np.pi * ROTATION_FREQ * time)
    + 0.1 * np.sin(2 * np.pi * 2 * ROTATION_FREQ * time)
    + np.random.normal(0, 0.05, total_samples)
)

# ==========================================
# 4. GENERATE ABNORMAL VIBRATION
# ==========================================

abnormal_signal = (
    0.7 * np.sin(2 * np.pi * ROTATION_FREQ * time)
    + 0.3 * np.sin(2 * np.pi * 2 * ROTATION_FREQ * time)
    + 0.2 * np.sin(2 * np.pi * 3 * ROTATION_FREQ * time)
    + np.random.normal(0, 0.12, total_samples)
)

# Add periodic vibration impacts
impact_interval = int(SAMPLING_RATE * 0.25)

for i in range(SAMPLING_RATE * 5, total_samples, impact_interval):
    abnormal_signal[i] += 1.0

# ==========================================
# 5. COMBINE BOTH CONDITIONS
# ==========================================

half_samples = total_samples // 2

vibration = np.concatenate([
    normal_signal[:half_samples],
    abnormal_signal[half_samples:]
])

condition = np.concatenate([
    np.repeat("Normal", half_samples),
    np.repeat("Abnormal", total_samples - half_samples)
])

label = np.concatenate([
    np.zeros(half_samples, dtype=int),
    np.ones(total_samples - half_samples, dtype=int)
])

# ==========================================
# 6. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame({
    "timestamp_s": time,
    "vibration_g": vibration,
    "condition": condition,
    "label": label
})

# ==========================================
# 7. SAVE DATASET
# ==========================================

project_dir = Path(__file__).resolve().parents[1]
output_dir = project_dir / "Data"

output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "motor_vibration.csv"

df.to_csv(output_file, index=False)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("===================================")
print("MOTOR VIBRATION DATA GENERATED")
print("===================================")

print(f"Sampling Rate : {SAMPLING_RATE} Hz")
print(f"Duration      : {DURATION} seconds")
print(f"Total Samples : {len(df)}")

print("\nCondition Distribution:")
print(df["condition"].value_counts())

print("\nDataset Preview:")
print(df.head())

print("\nDataset saved at:")
print(output_file)