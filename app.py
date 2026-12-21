import hmac
import os

import pandas as pd
import streamlit as st

from src.config import COORDINATES
from src.data_loader import read
from src.predict import forecast, hourly
from src.rules import compliance, delays, journeys, route_alerts

st.set_page_config(page_title="ASTMAS", layout="wide")
st.title("Afghanistan Smart Transport Monitoring & Analytics")
st.caption("Demonstration on synthetic data. Alerts are for investigation, not proof of a violation.")
secret = os.environ.get("ASTMAS_PASSWORD")
if not secret:
    st.error("Set the ASTMAS_PASSWORD environment variable and restart.")
    st.stop()
if not st.session_state.get("ok"):
    entered = st.text_input("Password", type="password")
    if not hmac.compare_digest(entered.encode(), secret.encode()):
        st.stop()
    st.session_state["ok"] = True
    st.rerun()
obs, trips = st.cache_data(ttl=60)(journeys)()
vehicles = read("vehicles")
page = st.sidebar.radio("Section", ["Overview", "Vehicle Search", "Movement History", "Route Monitoring",
                                    "Delay Reports", "Permit and Payment", "Transport Analytics", "Demand Prediction"])
st.header(page)

if page == "Overview":
    a, b, c = st.columns(3)
    a.metric("Vehicles", len(vehicles))
    b.metric("Observations", len(obs))
    c.metric("Journeys", len(trips))
    counts = obs["checkpoint"].value_counts()
    st.bar_chart(counts)
    points = pd.DataFrame([(*COORDINATES[n], 3000 + 30000 * c / counts.max()) for n, c in counts.items()],
                          columns=["lat", "lon", "size"])
    st.map(points, size="size")
elif page == "Vehicle Search":
    text = st.text_input("Plate number", "AFG-1000")
    st.dataframe(vehicles[vehicles["plate"].str.contains(text.strip(), case=False, regex=False)]
                 .merge(read("permits"), how="left").merge(read("payments"), how="left"))
elif page == "Movement History":
    plate = st.selectbox("Plate", sorted(obs["plate"].unique()))
    history = obs[obs["plate"] == plate]
    if len(history):
        st.write(f"First seen: {history.iloc[0]['checkpoint']} | Last seen: {history.iloc[-1]['checkpoint']}")
    st.dataframe(history[["time", "checkpoint"]])
    st.subheader("Journeys and travel time (minutes)")
    st.dataframe(trips[trips["plate"] == plate])
elif page == "Route Monitoring":
    alerts = route_alerts()
    st.metric("Possible deviations", len(alerts))
    st.dataframe(alerts)
elif page == "Delay Reports":
    late = delays()
    st.metric("Delayed legs", len(late))
    st.dataframe(late.sort_values("repeat_count", ascending=False))
elif page == "Permit and Payment":
    st.dataframe(compliance())
    st.subheader("Observed activity not matching records")
    st.dataframe(route_alerts())
elif page == "Transport Analytics":
    seen = obs.merge(read("checkpoints"))
    st.subheader("Activity by province (lowest bars suggest less service)")
    st.bar_chart(seen["province"].value_counts())
    st.subheader("Busiest routes")
    st.bar_chart((trips["origin"] + " → " + trips["destination"]).value_counts())
    st.subheader("By hour")
    st.bar_chart(obs["time"].dt.hour.value_counts().sort_index())
    st.subheader("By weekday")
    st.bar_chart(obs["time"].dt.day_name().value_counts())
    st.subheader("Trips per vehicle")
    st.dataframe(trips["plate"].value_counts())
    st.subheader("Trips over time")
    st.line_chart(trips.groupby(trips["start"].dt.date).size())
else:
    data = forecast()
    kind = st.selectbox("Vehicle type", sorted(data["vehicle_type"].unique()), index=2)
    data = data[data["vehicle_type"] == kind]
    st.caption("Predicts vehicle trips, not passenger numbers.")
    st.line_chart(data.pivot_table(index="date", columns="route", values="predicted_trips"))
    st.subheader("Expected daily trips by departure area")
    st.bar_chart(data.assign(area=data["route"].str.split(" → ").str[0]).groupby(["date", "area"])["predicted_trips"].sum().groupby("area").mean())
    st.subheader("Estimated trips by departure hour")
    st.bar_chart(hourly(data))
    st.subheader("Highest demand days and routes")
    st.dataframe(data.nlargest(15, "predicted_trips"))
