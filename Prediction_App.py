# ============================================================
# AI-Driven Smart Grid Stability Monitor
# Streamlit UI - Regression Based Predictive Maintenance
# Includes: single prediction + real-time streaming simulation
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import time
import matplotlib.pyplot as plt

# ----------------------------
# Configuration & Constants
# ----------------------------
MODEL_FILE = "smart_grid_regression_model.pkl"
SCALER_FILE = "scaler.pkl"

FEATURE_NAMES = [
    "tau1","tau2","tau3","tau4",
    "p1","p2","p3","p4",
    "g1","g2","g3","g4"
]

st.set_page_config(page_title="Smart Grid Stability Monitor", layout="centered")

# ----------------------------
# Load model & scaler
# ----------------------------
@st.cache_resource
def load_model_and_scaler():
    if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
        return None, None
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    return model, scaler

model, scaler = load_model_and_scaler()

# ----------------------------
# Header
# ----------------------------
st.title("🔌 AI-Driven Smart Grid Stability Monitor")
st.markdown("Regression-based predictive maintenance — predict continuous stability index (stab) and trigger alerts")

if model is None or scaler is None:
    st.error("Model or scaler not found. Place `smart_grid_regression_model.pkl` and `scaler.pkl` in this folder.")
    st.stop()

st.success("Model & scaler loaded ✅")

# ----------------------------
# Input section (user-friendly labels)
# ----------------------------
st.header("Input Smart Grid Sensor Parameters")

st.subheader("⚡ Node Response Times (seconds)")
tau1 = st.number_input("Node 1 Response Time", value=6.53052661542757, format="%.12f")
tau2 = st.number_input("Node 2 Response Time", value=6.78178989860924, format="%.12f")
tau3 = st.number_input("Node 3 Response Time", value=4.34969522452047, format="%.12f")
tau4 = st.number_input("Node 4 Response Time", value=8.67313819998627, format="%.12f")

st.subheader("🔋 Node Power Output (pu)")
p1 = st.number_input("Node 1 Power Output", value=3.49280712530602, format="%.12f")
p2 = st.number_input("Node 2 Power Output", value=-1.39028526338323, format="%.12f")
p3 = st.number_input("Node 3 Power Output", value=-1.53219257925325, format="%.12f")
p4 = st.number_input("Node 4 Power Output", value=-0.570329282669537, format="%.12f")

st.subheader("🎛 Control Gain Factors")
g1 = st.number_input("Node 1 Control Gain", value=0.0730555567622988, format="%.12f")
g2 = st.number_input("Node 2 Control Gain", value=0.50544104823246, format="%.12f")
g3 = st.number_input("Node 3 Control Gain", value=0.378760930415059, format="%.12f")
g4 = st.number_input("Node 4 Control Gain", value=0.942630832928815, format="%.12f")

# maintain internal order used in training
input_list = [
    tau1, tau2, tau3, tau4,
    p1, p2, p3, p4,
    g1, g2, g3, g4
]

# ----------------------------
# Alert threshold settings
# ----------------------------
st.markdown("### ⚙️ Alert Threshold Configuration")
alert_margin = st.number_input(
    "Safety margin near zero (predicted_stab > margin = UNSTABLE)",
    value=0.05, step=0.01, format="%.2f"
)

# Option to show feature importance in an expander
show_feature_importance = st.checkbox("Show Model Feature Importance (optional)", value=False)

# ----------------------------
# Single prediction button
# ----------------------------
if st.button("🔎 Predict Stability (single)"):
    input_df = pd.DataFrame([input_list], columns=FEATURE_NAMES)
    try:
        input_scaled = scaler.transform(input_df)
    except Exception as e:
        st.error(f"Error scaling input: {e}")
        st.stop()

    predicted_stab = float(model.predict(input_scaled)[0])
    st.subheader("📊 Prediction Result")
    st.metric("Predicted Stability Index (stab)", f"{predicted_stab:.5f}")

    # decision
    if predicted_stab > alert_margin:
        status = "⚠ UNSTABLE – Immediate Maintenance Required"
        color = "#ff4b4b"
    elif predicted_stab > 0:
        status = "⚠ Borderline Instability – Preventive Check Recommended"
        color = "#ff9f43"
    else:
        status = "✅ Stable Operation"
        color = "#2ecc71"

    st.markdown(
        f"""
        <div style="
            background:{color};
            padding:18px;
            border-radius:8px;
            color:white;
            text-align:center;
            font-weight:700;
            font-size:18px;">
            {status}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"**Decision logic:** predicted_stab > {alert_margin} → UNSTABLE; -{alert_margin}..{alert_margin} → WARNING; else STABLE."
    )

    # show feature importance if requested
    if show_feature_importance:
        with st.expander("Model Feature Importance (click to expand)"):
            if hasattr(model, "feature_importances_"):
                importance_df = pd.DataFrame({
                    "Feature": [
                        "Node 1 Response Time", "Node 2 Response Time",
                        "Node 3 Response Time", "Node 4 Response Time",
                        "Node 1 Power Output", "Node 2 Power Output",
                        "Node 3 Power Output", "Node 4 Power Output",
                        "Node 1 Control Gain", "Node 2 Control Gain",
                        "Node 3 Control Gain", "Node 4 Control Gain"
                    ],
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False)
                st.dataframe(importance_df.reset_index(drop=True))
            else:
                st.info("Feature importance not available for this model object.")

# ----------------------------
# Real-time streaming simulation
# ----------------------------
st.markdown("---")
st.header("🔄 Real-Time Streaming Simulation")

col1, col2 = st.columns([2, 1])
with col1:
    run_stream = st.checkbox("Start Live Data Stream (simulation)", key="run_stream")
    max_steps = st.number_input("Number of simulated time steps", min_value=10, max_value=1000, value=60, step=10)
    interval = st.number_input("Interval between steps (seconds)", min_value=0.1, max_value=5.0, value=1.0, step=0.1, format="%.1f")
    noise_sigma = st.number_input("Sensor noise std-dev (for simulation)", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.3f")
with col2:
    st.markdown("**Streaming Controls**")
    st.caption("Toggle the checkbox to start/stop. The loop checks the checkbox each step and stops if you uncheck it.")

# placeholders for live display
live_metric = st.empty()
live_status = st.empty()
live_chart = st.empty()
stream_info = st.empty()

# use base_input from current input_list when streaming begins
if st.session_state.get("run_stream", False):
    base_input = np.array(input_list, dtype=float)
    stability_vals = []
    timestamps = []

    for step in range(int(max_steps)):
        # if checkbox was unchecked mid-run, break
        if not st.session_state.get("run_stream", False):
            stream_info.info("Streaming stopped by user.")
            break

        # simulate sensor reading with noise
        noise = np.random.normal(0, noise_sigma, size=12)
        simulated = base_input + noise

        # scale & predict
        try:
            sim_df = pd.DataFrame([simulated], columns=FEATURE_NAMES)
            sim_scaled = scaler.transform(sim_df)
            pred = float(model.predict(sim_scaled)[0])
        except Exception as e:
            st.error(f"Error during streaming prediction: {e}")
            break

        stability_vals.append(pred)
        timestamps.append(step)

        # update metric and status
        live_metric.metric("Live Stability Index", f"{pred:.5f}")

        if pred > alert_margin:
            s = "⚠ UNSTABLE"
            color = "red"
        elif pred > 0:
            s = "⚠ WARNING"
            color = "orange"
        else:
            s = "✅ STABLE"
            color = "green"

        live_status.markdown(f"<h2 style='color:{color}; text-align:center'>{s}</h2>", unsafe_allow_html=True)

        # plot live chart
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(timestamps, stability_vals, marker='o', linewidth=1)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax.axhline(y=alert_margin, color='red', linestyle=':', linewidth=0.8)
        ax.set_xlabel("Time step")
        ax.set_ylabel("Predicted stab")
        ax.set_title("Live Stability Index")
        ax.grid(True, linestyle=':', linewidth=0.5)
        live_chart.pyplot(fig)

        # small info
        stream_info.info(f"Step {step+1}/{int(max_steps)} — interval {interval}s — noise σ={noise_sigma}")

        # sleep for interval
        time.sleep(float(interval))

    # streaming finished
    if st.session_state.get("run_stream", False):
        stream_info.success("Streaming simulation completed.")
    else:
        stream_info.info("Streaming stopped.")

else:
    st.info("Start the live data stream by checking 'Start Live Data Stream (simulation)'. The app will simulate noisy sensor readings and show live predictions.")

# ----------------------------
# Footer
# ----------------------------
st.markdown("---")
st.caption("IST361 Term Project — AI-Driven Predictive Maintenance for Smart Grids")