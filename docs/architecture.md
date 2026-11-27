
# MOTORGUARD – System Architecture

## 1. IoT Data Acquisition and Monitoring

```mermaid
flowchart TD
    A["Wokwi Simulation"] --> B["ESP32 + MPU6050"]
    B --> C["Wi-Fi Connection"]
    C --> D["HiveMQ MQTT Broker"]
    D --> E["Python MQTT Receiver"]
    E --> F["CSV Live Data Storage"]
    F --> G["Streamlit Live Monitoring Dashboard"]
```

## 2. Vibration Analysis and Machine Learning

```mermaid
flowchart TD
    A["Synthetic Motor Vibration Dataset"] --> B["Data Preprocessing"]
    B --> C["Feature Extraction"]
    C --> D["RMS, Standard Deviation, Kurtosis, Crest Factor"]
    D --> E["Isolation Forest"]
    E --> F["Anomaly Detection Results"]
    F --> G["Model Evaluation"]
    G --> H["Accuracy, Precision, Recall, F1-score"]
    H --> I["Streamlit Dashboard"]
```

## 3. System Description

MOTORGUARD consists of two main processing pipelines:

1. **IoT Monitoring Pipeline:** Collects simulated accelerometer readings and synthetic vibration telemetry from the ESP32 simulation, transfers them through MQTT, and displays the incoming data through the Streamlit dashboard.

2. **Machine Learning Pipeline:** Processes a separate synthetic vibration dataset, extracts statistical features, detects anomalous patterns using Isolation Forest, and evaluates model performance.

The two pipelines are currently presented in the same application but are not directly connected for real-time machine learning inference.