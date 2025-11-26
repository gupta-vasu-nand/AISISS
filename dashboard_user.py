# dashboard.py
import streamlit as st
import requests
import pandas as pd

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="AISISS Dashboard", layout="wide")

st.title("AI-Powered Smart Irrigation Scheduling System (AISISS)")

zone_id = st.sidebar.selectbox("Select Zone", [1, 2, 3])
horizon = st.sidebar.slider("Prediction Horizon (hours)", 1, 24, 6)

st.sidebar.markdown("Click buttons below to fetch predictions and recommendations.")

if st.sidebar.button("Fetch Latest Data"):
    resp = requests.get(f"{API_BASE}/latest_data")
    if resp.status_code == 200:
        data = pd.DataFrame(resp.json())
        st.subheader("Recent Simulated Sensor Data")
        st.dataframe(data.tail(50))
        st.line_chart(data.set_index("timestamp")[["soil_moisture"]])
    else:
        st.error("Failed to fetch data")

col1, col2 = st.columns(2)

with col1:
    if st.button("Predict Moisture"):
        req = {"zone_id": zone_id, "horizon_hours": horizon}
        resp = requests.post(f"{API_BASE}/predict_moisture", json=req)
        if resp.status_code == 200:
            out = resp.json()
            st.subheader("Predicted Moisture (next hours)")
            st.write(out["predicted_moisture"])
        else:
            st.error("Moisture prediction failed")

with col2:
    if st.button("Predict Yield"):
        req = {"zone_id": zone_id}
        resp = requests.post(f"{API_BASE}/predict_yield", json=req)
        if resp.status_code == 200:
            out = resp.json()
            st.subheader("Predicted Yield Index")
            st.metric(label=f"Zone {zone_id} ({out['crop_type']})", value=out["predicted_yield"])
        else:
            st.error("Yield prediction failed")

st.markdown("---")

if st.button("Get Irrigation Recommendation"):
    req = {"zone_id": zone_id, "horizon_hours": horizon}
    resp = requests.post(f"{API_BASE}/recommend_irrigation", json=req)
    if resp.status_code == 200:
        out = resp.json()
        st.subheader("Irrigation Recommendation")
        st.write(f"**Recommendation:** {out['recommendation']}")
        st.write(f"**Reason:** {out['reason']}")
        st.write("Predicted moisture:", out["predicted_moisture"])
    else:
        st.error("Failed to get recommendation")
