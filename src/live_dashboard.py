
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MOTORGUARD | Live Monitoring",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# FILE CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
CSV_FILE = PROJECT_DIR / "Data" / "live_vibration.csv"

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #ffffff;
}

[data-testid="stMetric"] {
    background-color: #1c2330;
    padding: 18px;
    border-radius: 10px;
    border: 1px solid #303b4b;
}

[data-testid="stMetricValue"] {
    color: #00d4ff;
}

h1, h2, h3 {
    color: #00d4ff;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# HEADER
# ==========================================

st.title("⚙️ MOTORGUARD")
st.subheader("Live Motor Sensor Monitoring")

st.caption(
    "ESP32 + MPU6050 | Wokwi Simulation | MQTT HiveMQ | Python"
)

st.divider()

# ==========================================
# LOAD SENSOR DATA
# ==========================================

@st.cache_data(ttl=2)
def load_sensor_data():
    if not CSV_FILE.exists():
        return pd.DataFrame()

    try:
        data = pd.read_csv(CSV_FILE)

        if data.empty:
            return data

        data["timestamp"] = pd.to_datetime(data["timestamp"])
        return data

    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("MOTORGUARD")
st.sidebar.caption("Industrial IoT Monitoring")

if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

st.sidebar.info(
    "Data berasal dari simulasi sensor MPU6050 "
    "di Wokwi dan diterima melalui MQTT."
)

# ==========================================
# DISPLAY DATA
# ==========================================

df = load_sensor_data()

if df.empty:

    st.warning(
        "Belum ada data sensor. "
        "Jalankan simulasi Wokwi dan MQTT Receiver."
    )

else:

    latest = df.iloc[-1]

    # KPI METRICS

    st.subheader("Sensor Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Samples",
        f"{len(df):,}"
    )

    col2.metric(
        "Acceleration X",
        f"{latest['acceleration_x']:.2f} m/s²"
    )

    col3.metric(
        "Acceleration Y",
        f"{latest['acceleration_y']:.2f} m/s²"
    )

    col4.metric(
        "Acceleration Z",
        f"{latest['acceleration_z']:.2f} m/s²"
    )

    st.divider()

    # LATEST DATA

    st.subheader("Latest Sensor Reading")

    st.write(
        "Last received:",
        latest["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
    )

    # ACCELERATION CHART

    st.subheader("Acceleration Monitoring")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["acceleration_x"],
        mode="lines+markers",
        name="Acceleration X"
    ))

    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["acceleration_y"],
        mode="lines+markers",
        name="Acceleration Y"
    ))

    fig.add_trace(go.Scatter(
        x=df["timestamp"],
        y=df["acceleration_z"],
        mode="lines+markers",
        name="Acceleration Z"
    ))

    fig.update_layout(
        template="plotly_dark",
        height=450,
        xaxis_title="Timestamp",
        yaxis_title="Acceleration (m/s²)",
        hovermode="x unified",
        legend_title="Sensor Axis"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # RAW DATA TABLE

    st.subheader("Sensor Data Log")

    st.dataframe(
        df.sort_values("timestamp", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    # DOWNLOAD CSV

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Sensor Data CSV",
        data=csv_data,
        file_name="motorguard_live_sensor_data.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "MOTORGUARD Predictive Maintenance Prototype | "
    "Sensor readings are simulated using Wokwi. "
    "They are not measurements from a physical electric motor."
)