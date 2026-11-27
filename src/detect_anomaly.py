
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import kurtosis
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Path dataset dan output
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "Data" / "motor_vibration.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

# 3. Feature extraction
window_size = 250
features = []

for start in range(0, len(df), window_size):
    window = df.iloc[start:start + window_size]
    signal = window["vibration_g"].to_numpy()

    rms = np.sqrt(np.mean(signal ** 2))
    std = np.std(signal)
    kurt = kurtosis(signal)
    crest_factor = np.max(np.abs(signal)) / (rms + 1e-10)

    actual = int((window["label"] == 1).any())

    features.append({
        "RMS": rms,
        "Std": std,
        "Kurtosis": kurt,
        "Crest_Factor": crest_factor,
        "Actual": actual
    })

feature_df = pd.DataFrame(features)

# 4. Pisahkan data berdasarkan kondisi
normal_data = feature_df[feature_df["Actual"] == 0]
abnormal_data = feature_df[feature_df["Actual"] == 1]

# 5. Training dan testing
normal_train, normal_test = train_test_split(
    normal_data,
    test_size=0.3,
    random_state=42
)

# Gabungkan data normal dan abnormal untuk testing
test_data = pd.concat(
    [normal_test, abnormal_data],
    ignore_index=True
)

X_train = normal_train[
    ["RMS", "Std", "Kurtosis", "Crest_Factor"]
]

X_test = test_data[
    ["RMS", "Std", "Kurtosis", "Crest_Factor"]
]

y_true = test_data["Actual"]

# 6. Training Isolation Forest
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42
)

model.fit(X_train)

# 7. Anomaly detection
predictions = model.predict(X_test)

y_pred = np.where(predictions == -1, 1, 0)

# 8. Evaluasi model
accuracy = accuracy_score(y_true, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Training Normal Windows:", len(normal_train))
print("Testing Windows:", len(test_data))

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Abnormal"],
        zero_division=0
    )
)

# 9. Simpan hasil testing
test_data = test_data.copy()
test_data["Predicted"] = y_pred
test_data["Detection_Result"] = np.where(
    y_pred == 1, "Anomaly", "Normal"
)

result_path = OUTPUT_DIR / "anomaly_detection_results.csv"
test_data.to_csv(result_path, index=False)

print("\nResults saved at:")
print(result_path)
