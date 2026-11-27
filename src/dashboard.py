import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MOTORGUARD | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# 2. INDUSTRIAL DARK THEME
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #253247;
}

[data-testid="stMetric"] {
    background: #151f30;
    border: 1px solid #26364d;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
}

p, label {
    color: #94a3b8;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #26364d;
    border-radius: 10px;
}

.stButton button {
    background: #0891b2;
    color: white;
    border-radius: 8px;
    border: none;
}

hr {
    border-color: #26364d;
}

.status-normal {
    background: #123323;
    border: 1px solid #22c55e;
    color: #4ade80;
    padding: 12px 16px;
    border-radius: 10px;
    font-weight: 700;
}

.status-abnormal {
    background: #3b1d1d;
    border: 1px solid #ef4444;
    color: #f87171;
    padding: 12px 16px;
    border-radius: 10px;
    font-weight: 700;
}

.status-unknown {
    background: #263449;
    border: 1px solid #64748b;
    color: #cbd5e1;
    padding: 12px 16px;
    border-radius: 10px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. FILE PATH
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "Data" / "motor_vibration.csv"
RESULT_PATH = BASE_DIR / "outputs" / "anomaly_detection_results.csv"
LIVE_DATA_PATH = BASE_DIR / "Data" / "live_vibration.csv"

# ==================================================
# 4. LOAD HISTORICAL DATA
# ==================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_results():
    return pd.read_csv(RESULT_PATH)


# ==================================================
# 5. LOAD LIVE MQTT DATA
# ==================================================

@st.cache_data(ttl=2)
def load_live_data():

    if not LIVE_DATA_PATH.exists():
        return pd.DataFrame()

    try:
        live_df = pd.read_csv(LIVE_DATA_PATH)

        if live_df.empty:
            return live_df

        required_columns = [
            "timestamp",
            "acceleration_x",
            "acceleration_y",
            "acceleration_z",
            "vibration_g",
            "condition"
        ]

        # Tambahkan kolom jika belum tersedia
        for column in required_columns:
            if column not in live_df.columns:
                live_df[column] = np.nan

        live_df = live_df[required_columns].copy()

        live_df["timestamp"] = pd.to_datetime(
            live_df["timestamp"],
            errors="coerce"
        )

        numeric_columns = [
            "acceleration_x",
            "acceleration_y",
            "acceleration_z",
            "vibration_g"
        ]

        for column in numeric_columns:
            live_df[column] = pd.to_numeric(
                live_df[column],
                errors="coerce"
            )

        live_df["condition"] = (
            live_df["condition"]
            .astype("string")
            .str.strip()
            .str.title()
        )

        live_df = live_df.dropna(
            subset=["timestamp"]
        )

        live_df = live_df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        return live_df

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError,
        ValueError
    ):
        return pd.DataFrame()


# ==================================================
# 6. LOAD MAIN DATA
# ==================================================

try:
    df = load_data()
    results = load_results()

except FileNotFoundError as error:
    st.error(f"File tidak ditemukan: {error}")
    st.stop()

if df.empty or results.empty:
    st.error("Dataset utama atau hasil evaluasi masih kosong.")
    st.stop()

# ==================================================
# 7. VALIDATE DATA
# ==================================================

required_data_columns = [
    "timestamp_s",
    "vibration_g",
    "condition"
]

missing_data_columns = [
    column for column in required_data_columns
    if column not in df.columns
]

if missing_data_columns:
    st.error(
        f"Kolom dataset tidak ditemukan: {missing_data_columns}"
    )
    st.stop()

required_result_columns = [
    "Actual",
    "Predicted",
    "Detection_Result"
]

missing_result_columns = [
    column for column in required_result_columns
    if column not in results.columns
]

if missing_result_columns:
    st.error(
        f"Kolom hasil evaluasi tidak ditemukan: "
        f"{missing_result_columns}"
    )
    st.stop()

# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.markdown("# ⚙️ MOTORGUARD")
st.sidebar.caption("INDUSTRIAL MONITORING SYSTEM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Vibration Analysis",
        "Anomaly Detection",
        "Dataset",
        "Live Monitoring"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM INFORMATION")
st.sidebar.caption("Project: Predictive Maintenance")
st.sidebar.caption("Model: Isolation Forest")
st.sidebar.caption("Data: Simulated Vibration")
st.sidebar.caption("Sampling Rate: 1000 Hz")
st.sidebar.caption("Communication: MQTT / HiveMQ")

# ==================================================
# 9. HISTORICAL DATA FILTERS
# ==================================================

st.sidebar.divider()
st.sidebar.markdown("### DATA FILTERS")

condition_options = ["Normal", "Abnormal"]

selected_conditions = st.sidebar.multiselect(
    "Motor Condition",
    options=condition_options,
    default=condition_options
)

min_time = float(df["timestamp_s"].min())
max_time = float(df["timestamp_s"].max())

if min_time == max_time:
    selected_time = (min_time, max_time)
    st.sidebar.caption("Time Range: Single timestamp")
else:
    selected_time = st.sidebar.slider(
        "Time Range (seconds)",
        min_value=min_time,
        max_value=max_time,
        value=(min_time, max_time),
        step=0.1
    )

filtered_df = df[
    (df["condition"].isin(selected_conditions)) &
    (df["timestamp_s"] >= selected_time[0]) &
    (df["timestamp_s"] <= selected_time[1])
].copy()

st.sidebar.caption(
    f"Filtered Samples: {len(filtered_df):,}"
)

# ==================================================
# 10. HEADER
# ==================================================

st.markdown(
    "<h1>INDUSTRIAL IoT MONITORING</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "Electric Motor Predictive Maintenance & Anomaly Detection"
)

st.divider()

# ==================================================
# 11. GENERAL KPI
# ==================================================

total_samples = len(filtered_df)
total_windows = len(results)

anomaly_count = int(
    (results["Predicted"] == 1).sum()
)

normal_count = int(
    (results["Predicted"] == 0).sum()
)

anomaly_percentage = (
    anomaly_count / total_windows * 100
    if total_windows > 0 else 0
)

# ==================================================
# 12. OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.subheader("SYSTEM OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "FILTERED SAMPLES",
        f"{total_samples:,}"
    )

    c2.metric(
        "TEST WINDOWS",
        total_windows
    )

    c3.metric(
        "NORMAL WINDOWS",
        normal_count
    )

    c4.metric(
        "ANOMALY WINDOWS",
        anomaly_count,
        delta=f"{anomaly_percentage:.1f}% of test windows",
        delta_color="inverse"
    )

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:

        st.subheader("MOTOR VIBRATION SIGNAL")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=filtered_df["timestamp_s"],
            y=filtered_df["vibration_g"],
            mode="lines",
            name="Vibration",
            line=dict(color="#38bdf8", width=1)
        ))

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#151f30",
            height=370,
            xaxis_title="Time (seconds)",
            yaxis_title="Acceleration (g)",
            margin=dict(l=20, r=20, t=30, b=20)
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        st.subheader("ACTUAL CONDITION")

        condition_counts = (
            filtered_df["condition"]
            .value_counts()
            .reindex(["Normal", "Abnormal"], fill_value=0)
        )

        fig2 = go.Figure(data=[go.Pie(
            labels=condition_counts.index,
            values=condition_counts.values,
            hole=0.65,
            marker=dict(
                colors=["#22c55e", "#f97316"]
            )
        )])

        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            height=370,
            showlegend=True,
            margin=dict(l=10, r=10, t=30, b=10)
        )

        st.plotly_chart(fig2, width="stretch")

    st.divider()

    st.subheader("MOTOR CONDITION SUMMARY")

    if filtered_df.empty:
        st.warning(
            "No data available for the selected filters."
        )
    else:
        st.info(
            f"Displaying {len(filtered_df):,} samples "
            f"from {selected_time[0]:.1f} to "
            f"{selected_time[1]:.1f} seconds."
        )

    st.caption(
        "Historical dataset uses simulated vibration signals "
        "and does not represent live physical motor measurements."
    )

# ==================================================
# 13. VIBRATION ANALYSIS PAGE
# ==================================================

elif page == "Vibration Analysis":

    st.subheader("VIBRATION SIGNAL ANALYSIS")

    if filtered_df.empty:

        st.warning(
            "No data available for the selected filters."
        )

    else:

        fig = px.line(
            filtered_df,
            x="timestamp_s",
            y="vibration_g",
            color="condition",
            color_discrete_map={
                "Normal": "#22c55e",
                "Abnormal": "#f97316"
            },
            title="Motor Vibration Over Time"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#151f30",
            height=500,
            xaxis_title="Time (seconds)",
            yaxis_title="Vibration (g)"
        )

        st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("FEATURE COMPARISON")

    feature_options = [
        "RMS",
        "Std",
        "Kurtosis",
        "Crest_Factor"
    ]

    available_features = [
        column for column in feature_options
        if column in results.columns
    ]

    if available_features:

        feature = st.selectbox(
            "Select Feature",
            available_features
        )

        fig2 = px.box(
            results,
            x="Actual",
            y=feature,
            color="Actual",
            title=f"{feature} Distribution"
        )

        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#151f30",
            height=400
        )

        st.plotly_chart(fig2, width="stretch")

    else:
        st.warning(
            "Feature columns are not available in evaluation results."
        )

# ==================================================
# 14. ANOMALY DETECTION & MODEL EVALUATION
# ==================================================

elif page == "Anomaly Detection":

    st.subheader("ISOLATION FOREST RESULTS")

    actual = results["Actual"].astype(int)
    predicted = results["Predicted"].astype(int)

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        pos_label=1,
        zero_division=0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ACCURACY", f"{accuracy * 100:.2f}%")
    c2.metric("PRECISION", f"{precision * 100:.2f}%")
    c3.metric("RECALL", f"{recall * 100:.2f}%")
    c4.metric("F1-SCORE", f"{f1 * 100:.2f}%")

    st.divider()

    st.subheader("CONFUSION MATRIX")

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    fig_cm = go.Figure(data=go.Heatmap(
        z=cm,
        x=["Predicted Normal", "Predicted Abnormal"],
        y=["Actual Normal", "Actual Abnormal"],
        text=cm,
        texttemplate="%{text}",
        colorscale=[
            [0, "#151f30"],
            [1, "#0891b2"]
        ],
        showscale=False
    ))

    fig_cm.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#151f30",
        height=400,
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class"
    )

    st.plotly_chart(fig_cm, width="stretch")

    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("TRUE NEGATIVE", tn)
    c2.metric("FALSE POSITIVE", fp)
    c3.metric("FALSE NEGATIVE", fn)
    c4.metric("TRUE POSITIVE", tp)

    st.divider()

    st.subheader("CLASSIFICATION REPORT")

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Normal", "Abnormal"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        width="stretch"
    )

    st.divider()

    st.subheader("ANOMALY DETECTION DISTRIBUTION")

    detection_counts = results[
        "Detection_Result"
    ].value_counts()

    fig = px.bar(
        x=detection_counts.index,
        y=detection_counts.values,
        color=detection_counts.index,
        color_discrete_map={
            "Normal": "#22c55e",
            "Anomaly": "#f97316"
        },
        labels={
            "x": "Detection Result",
            "y": "Number of Windows"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#151f30",
        showlegend=False,
        height=400
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    st.subheader("DETECTION LOG")

    st.dataframe(
        results,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "DOWNLOAD DETECTION REPORT",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="anomaly_detection_results.csv",
        mime="text/csv"
    )

    st.caption(
        "Evaluation uses the held-out test dataset. "
        "Results are based on simulated vibration signals "
        "and should not be interpreted as validated "
        "industrial performance."
    )

# ==================================================
# 15. DATASET PAGE
# ==================================================

elif page == "Dataset":

    st.subheader("MOTOR VIBRATION DATASET")

    st.write("Filtered raw vibration dataset")

    st.dataframe(
        filtered_df.head(500),
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Showing up to 500 of {len(filtered_df):,} filtered samples."
    )

    st.subheader("DATASET STATISTICS")

    if not filtered_df.empty:

        st.dataframe(
            filtered_df[
                ["timestamp_s", "vibration_g"]
            ].describe(),
            width="stretch"
        )

    else:
        st.warning(
            "No data available for statistics."
        )

    st.download_button(
        "DOWNLOAD FILTERED DATASET",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_motor_vibration.csv",
        mime="text/csv"
    )

# ==================================================
# 16. LIVE MONITORING PAGE
# ==================================================

elif page == "Live Monitoring":

    st.subheader("LIVE SENSOR MONITORING")

    st.caption(
        "ESP32 + MPU6050 | Wokwi Simulation | MQTT HiveMQ"
    )

    st.info(
        "Dashboard diperbarui otomatis setiap 3 detik "
        "selama halaman Live Monitoring terbuka."
    )

    @st.fragment(run_every="3s")
    def render_live_monitoring():

        # ------------------------------------------
        # Refresh button
        # ------------------------------------------

        if st.button(
            "REFRESH SENSOR DATA",
            key="refresh_live_data"
        ):
            load_live_data.clear()
            st.rerun()

        live_df = load_live_data()

        if live_df.empty:

            st.warning(
                "No sensor data available. "
                "Please run Wokwi simulation and MQTT Receiver."
            )
            return

        # ------------------------------------------
        # Latest readings
        # ------------------------------------------

        latest = live_df.iloc[-1]

        valid_vibration = live_df.dropna(
            subset=["vibration_g"]
        )

        valid_condition = live_df[
            live_df["condition"].isin(
                ["Normal", "Abnormal"]
            )
        ]

        latest_vibration = (
            valid_vibration.iloc[-1]["vibration_g"]
            if not valid_vibration.empty
            else np.nan
        )

        latest_condition = (
            valid_condition.iloc[-1]["condition"]
            if not valid_condition.empty
            else "Unknown"
        )

        # ------------------------------------------
        # Sensor overview
        # ------------------------------------------

        st.subheader("SENSOR OVERVIEW")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "TOTAL SAMPLES",
            f"{len(live_df):,}"
        )

        c2.metric(
            "ACCELERATION X",
            f"{latest['acceleration_x']:.2f} m/s²"
            if pd.notna(latest["acceleration_x"])
            else "N/A"
        )

        c3.metric(
            "ACCELERATION Y",
            f"{latest['acceleration_y']:.2f} m/s²"
            if pd.notna(latest["acceleration_y"])
            else "N/A"
        )

        c4.metric(
            "ACCELERATION Z",
            f"{latest['acceleration_z']:.2f} m/s²"
            if pd.notna(latest["acceleration_z"])
            else "N/A"
        )

        st.divider()

        # ------------------------------------------
        # Vibration and condition metrics
        # ------------------------------------------

        st.subheader("MOTOR CONDITION")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "SYNTHETIC VIBRATION",
            f"{latest_vibration:.4f} g"
            if pd.notna(latest_vibration)
            else "N/A"
        )

        c2.metric(
            "MOTOR CONDITION",
            latest_condition
        )

        c3.metric(
            "NORMAL / ABNORMAL RECORDS",
            f"{len(valid_condition):,}"
        )

        if latest_condition == "Normal":

            st.markdown(
                '<div class="status-normal">'
                '● MOTOR STATUS: NORMAL'
                '</div>',
                unsafe_allow_html=True
            )

        elif latest_condition == "Abnormal":

            st.markdown(
                '<div class="status-abnormal">'
                '● MOTOR STATUS: ABNORMAL'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="status-unknown">'
                '● MOTOR STATUS: WAITING FOR CONDITION DATA'
                '</div>',
                unsafe_allow_html=True
            )

        st.caption(
            "Latest received timestamp: "
            + latest["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        )

        st.divider()

        # ------------------------------------------
        # Acceleration chart
        # ------------------------------------------

        st.subheader("ACCELERATION MONITORING")

        fig_acc = go.Figure()

        fig_acc.add_trace(go.Scatter(
            x=live_df["timestamp"],
            y=live_df["acceleration_x"],
            mode="lines",
            name="Acceleration X"
        ))

        fig_acc.add_trace(go.Scatter(
            x=live_df["timestamp"],
            y=live_df["acceleration_y"],
            mode="lines",
            name="Acceleration Y"
        ))

        fig_acc.add_trace(go.Scatter(
            x=live_df["timestamp"],
            y=live_df["acceleration_z"],
            mode="lines",
            name="Acceleration Z"
        ))

        fig_acc.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#151f30",
            height=420,
            xaxis_title="Timestamp",
            yaxis_title="Acceleration (m/s²)",
            hovermode="x unified",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )

        st.plotly_chart(
            fig_acc,
            width="stretch"
        )

        st.divider()

        # ------------------------------------------
        # Synthetic vibration chart
        # ------------------------------------------

        st.subheader("SYNTHETIC VIBRATION MONITORING")

        vibration_df = live_df.dropna(
            subset=["vibration_g"]
        )

        if vibration_df.empty:

            st.warning(
                "No synthetic vibration data available yet."
            )

        else:

            fig_vibration = go.Figure()

            fig_vibration.add_trace(go.Scatter(
                x=vibration_df["timestamp"],
                y=vibration_df["vibration_g"],
                mode="lines+markers",
                name="Synthetic Vibration",
                line=dict(
                    color="#38bdf8",
                    width=2
                ),
                marker=dict(size=5)
            ))

            fig_vibration.add_hline(
                y=0,
                line_dash="dash",
                line_color="#94a3b8"
            )

            fig_vibration.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                plot_bgcolor="#151f30",
                height=380,
                xaxis_title="Timestamp",
                yaxis_title="Synthetic Vibration (g)",
                hovermode="x unified"
            )

            st.plotly_chart(
                fig_vibration,
                width="stretch"
            )

        st.divider()

        # ------------------------------------------
        # Condition distribution
        # ------------------------------------------

        st.subheader("MOTOR CONDITION DISTRIBUTION")

        if valid_condition.empty:

            st.warning(
                "No motor condition records available."
            )

        else:

            condition_counts = (
                valid_condition["condition"]
                .value_counts()
                .reindex(
                    ["Normal", "Abnormal"],
                    fill_value=0
                )
            )

            fig_condition = go.Figure(
                data=[go.Pie(
                    labels=condition_counts.index,
                    values=condition_counts.values,
                    hole=0.65,
                    marker=dict(
                        colors=["#22c55e", "#ef4444"]
                    )
                )]
            )

            fig_condition.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0b1120",
                height=350
            )

            st.plotly_chart(
                fig_condition,
                width="stretch"
            )

        st.divider()

        # ------------------------------------------
        # Live data log
        # ------------------------------------------

        st.subheader("LIVE SENSOR DATA LOG")

        display_df = live_df.sort_values(
            "timestamp",
            ascending=False
        ).copy()

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "DOWNLOAD LIVE SENSOR DATA",
            data=live_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="motorguard_live_sensor_data.csv",
            mime="text/csv",
            key="download_live_sensor_data"
        )

        # ------------------------------------------
        # Data source explanation
        # ------------------------------------------

        st.divider()

        st.caption(
            "Data source: ESP32 and MPU6050 simulated in Wokwi, "
            "transmitted through MQTT HiveMQ and recorded by Python."
        )

        st.warning(
            "Technical note: Acceleration X, Y, and Z are readings "
            "from the simulated MPU6050. The vibration_g and "
            "condition fields are synthetic values generated by "
            "the ESP32 program. They are not direct measurements "
            "of physical motor vibration or validated failure diagnoses."
        )

    render_live_monitoring()

# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "MOTORGUARD | Industrial IoT Predictive Maintenance "
    "| Simulation-Based Prototype"
)