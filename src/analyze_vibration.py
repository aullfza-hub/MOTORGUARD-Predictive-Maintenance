
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

project_dir = Path(__file__).resolve().parents[1]

data_file = project_dir / "Data" / "motor_vibration.csv"
output_dir = project_dir / "outputs"

output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(data_file)

print("Dataset berhasil dibaca!")
print(df.head())

# ==========================================
# 2. SEPARATE CONDITIONS
# ==========================================

normal = df[df["condition"] == "Normal"]
abnormal = df[df["condition"] == "Abnormal"]

# ==========================================
# 3. CALCULATE VIBRATION FEATURES
# ==========================================

def calculate_features(signal):
    return {
        "RMS": np.sqrt(np.mean(signal ** 2)),
        "Standard Deviation": np.std(signal),
        "Kurtosis": kurtosis(signal)
    }

normal_features = calculate_features(normal["vibration_g"])
abnormal_features = calculate_features(abnormal["vibration_g"])

comparison = pd.DataFrame({
    "Normal": normal_features,
    "Abnormal": abnormal_features
})

print("\nVIBRATION FEATURE COMPARISON")
print(comparison.round(4))

# ==========================================
# 4. PLOT VIBRATION SIGNALS
# ==========================================

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# Normal signal: first 0.5 seconds
axes[0].plot(
    normal["timestamp_s"].iloc[:500],
    normal["vibration_g"].iloc[:500]
)

axes[0].set_title("Normal Motor Vibration")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Vibration (g)")
axes[0].grid(True)

# Abnormal signal: first 0.5 seconds
axes[1].plot(
    abnormal["timestamp_s"].iloc[:500],
    abnormal["vibration_g"].iloc[:500]
)

axes[1].set_title("Abnormal Motor Vibration")
axes[1].set_xlabel("Time (seconds)")
axes[1].set_ylabel("Vibration (g)")
axes[1].grid(True)

plt.tight_layout()

# ==========================================
# 5. SAVE RESULTS
# ==========================================

plot_file = output_dir / "vibration_comparison.png"
csv_file = output_dir / "feature_comparison.csv"

plt.savefig(plot_file, dpi=300)
comparison.to_csv(csv_file)

plt.show()

print("\nAnalysis completed!")
print("Graph saved at:", plot_file)
print("Feature comparison saved at:", csv_file)
