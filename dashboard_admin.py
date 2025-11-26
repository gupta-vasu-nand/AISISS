# dashboard.py

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ---------------------------------------------------
# PAGE CONFIG — MUST BE FIRST STREAMLIT STATEMENT
# ---------------------------------------------------
st.set_page_config(
    page_title="AISISS Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_BASE = "http://127.0.0.1:8000"

# ---------------------------------------------------
# THEME HANDLING
# ---------------------------------------------------
def apply_theme():
    theme = st.session_state.get("theme", "light")

    if theme == "dark":
        bg = "#0E0E0E"
        fg = "#FFFFFF"
        surface = "#1C1C1C"
    else:
        bg = "#FFFFFF"
        fg = "#000000"
        surface = "#F5F5F5"

    st.markdown(f"""
        <style>
            .block-container {{
                background-color: {bg};
                color: {fg};
            }}
            .stButton>button {{
                background-color: #4CAF50;
                color: white;
                border-radius: 8px;
                padding: 8px 16px;
                border: none;
            }}
            .stButton>button:hover {{
                background-color: #3e8e41;
            }}
            .card {{
                background-color: {surface};
                padding: 1rem;
                border-radius: 8px;
                margin-bottom: 1rem;
            }}
        </style>
    """, unsafe_allow_html=True)

# Initialize theme
if "theme" not in st.session_state:
    st.session_state.theme = "light"

apply_theme()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
with st.sidebar:
    st.title("🌿 AISISS Panel")

    if st.button("Toggle Theme"):
        st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
        st.rerun()

    st.markdown("---")

    zone_id = st.selectbox("Select Zone", [1, 2, 3])
    horizon = st.slider("Prediction Horizon (hours)", 1, 24, 6)

    if st.button("Fetch Latest Data"):
        try:
            resp = requests.get(f"{API_BASE}/latest_data")
            resp.raise_for_status()
            st.session_state.sensor_data = resp.json()
            st.success("Data loaded!")
        except:
            st.error("Server not reachable / Invalid API response")

# ---------------------------------------------------
# MAIN PAGE
# ---------------------------------------------------
st.title("AISISS – Smart Irrigation Dashboard")
st.markdown("---")

col1, col2, col3 = st.columns(3)
col1.metric("Zone", zone_id)
col2.metric("Horizon", f"{horizon} hrs")
col3.metric("Theme", st.session_state.theme.title())

# ---------------------------------------------------
# RECENT SENSOR DATA
# ---------------------------------------------------
if "sensor_data" in st.session_state:
    st.header("Recent Sensor Data")

    df = pd.DataFrame(st.session_state.sensor_data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    fig = px.line(
        df.tail(50),
        x="timestamp",
        y="soil_moisture",
        title="Soil Moisture Over Time"
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Raw Data Table"):
        st.dataframe(df.tail(50))

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------
st.header("Predictions")
left, right = st.columns(2)

# Moisture Prediction
with left:
    if st.button("Predict Moisture"):
        req = {"zone_id": zone_id, "horizon_hours": horizon}

        try:
            resp = requests.post(f"{API_BASE}/predict_moisture", json=req)
            resp.raise_for_status()

            pred = resp.json()
            st.session_state.moisture_pred = pred

            st.subheader("Moisture Forecast")

            hours = list(range(len(pred["predicted_moisture"])))
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=hours,
                y=pred["predicted_moisture"],
                mode="lines+markers"
            ))
            st.plotly_chart(fig, use_container_width=True)

        except:
            st.error("Prediction failed — check API")

# Yield Prediction
with right:
    if st.button("Predict Yield"):
        req = {"zone_id": zone_id}

        try:
            resp = requests.post(f"{API_BASE}/predict_yield", json=req)
            resp.raise_for_status()

            out = resp.json()
            st.metric("Yield Index", f"{out['predicted_yield']:.2f}")
            st.metric("Crop Type", out["crop_type"])

        except:
            st.error("Yield prediction failed")

# ---------------------------------------------------
# IRRIGATION RECOMMENDATION
# ---------------------------------------------------
st.markdown("---")
st.header("Irrigation Recommendation")

if st.button("Generate Recommendation"):
    req = {"zone_id": zone_id, "horizon_hours": horizon}

    try:
        resp = requests.post(f"{API_BASE}/recommend_irrigation", json=req)
        resp.raise_for_status()

        out = resp.json()

        st.success(out["recommendation"])
        st.write("Reason:", out["reason"])

        with st.expander("Details"):
            st.json(out)

    except:
        st.error("Recommendation failed — check backend API")

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")
st.markdown(
    "<center style='color:gray'>AISISS © 2025 – Smart Irrigation Prototype</center>",
    unsafe_allow_html=True
)
