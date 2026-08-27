import streamlit as st
import boto3
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(page_title="EV Battery Digital Twin", layout="wide")

TABLE_NAME = "ev_battery_telemetry"


@st.cache_resource
def get_table():
    dynamodb = boto3.resource(
        "dynamodb",
        region_name=os.getenv("AWS_DEFAULT_REGION", "ap-south-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )
    return dynamodb.Table(TABLE_NAME)


def load_data():
    table = get_table()
    response = table.scan()
    items = response["Items"]
    while "LastEvaluatedKey" in response:
        response = table.scan(ExclusiveStartKey=response["LastEvaluatedKey"])
        items.extend(response["Items"])

    df = pd.DataFrame(items)
    if df.empty:
        return df

    numeric_cols = ["cycle", "voltage", "temperature", "actual_soh_pct",
                     "predicted_soh_pct", "actual_rul_cycles", "predicted_rul_cycles"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col])

    df = df.sort_values("cycle").reset_index(drop=True)
    return df


st.title("EV Battery Digital Twin")
st.caption("Live SOH / RUL predictions + speed advisory -- ev-battery-twin-01")

if st.button("Refresh data"):
    st.cache_resource.clear()

df = load_data()

if df.empty:
    st.warning("No telemetry yet -- run mqtt_publisher.py to start streaming.")
else:
    latest = df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Cycle", int(latest["cycle"]))
    col2.metric("Predicted SOH", f"{latest['predicted_soh_pct']:.1f}%")
    col3.metric("Predicted RUL", f"{latest['predicted_rul_cycles']:.0f} cycles")

    advisory = latest.get("speed_advisory", {})
    if isinstance(advisory, dict) and advisory.get("feasible"):
        col4.metric("Recommended Speed", f"{advisory['recommended_speed_kmh']} km/h")
    else:
        col4.metric("Recommended Speed", "N/A")

    st.subheader("SOH: Actual vs Predicted")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=df["cycle"], y=df["actual_soh_pct"],
                               mode="lines", name="Actual SOH", line=dict(color="green")))
    fig1.add_trace(go.Scatter(x=df["cycle"], y=df["predicted_soh_pct"],
                               mode="lines", name="Predicted SOH", line=dict(color="orange", dash="dash")))
    fig1.update_layout(xaxis_title="Cycle", yaxis_title="SOH (%)", height=400)
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("RUL: Actual vs Predicted")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df["cycle"], y=df["actual_rul_cycles"],
                               mode="lines", name="Actual RUL", line=dict(color="blue")))
    fig2.add_trace(go.Scatter(x=df["cycle"], y=df["predicted_rul_cycles"],
                               mode="lines", name="Predicted RUL", line=dict(color="red", dash="dash")))
    fig2.update_layout(xaxis_title="Cycle", yaxis_title="RUL (cycles)", height=400)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Speed Advisory History")
    if "speed_advisory" in df.columns:
        advisory_df = pd.json_normalize(df["speed_advisory"])
        advisory_df["cycle"] = df["cycle"].values
        display_cols = [c for c in ["cycle", "recommended_speed_kmh", "final_soc_pct",
                                     "energy_consumption_wh_per_km"] if c in advisory_df.columns]
        st.dataframe(advisory_df[display_cols], use_container_width=True, height=300)

    st.subheader("Raw Telemetry")
    st.dataframe(
        df[["cycle", "voltage", "temperature", "actual_soh_pct", "predicted_soh_pct",
            "actual_rul_cycles", "predicted_rul_cycles"]],
        use_container_width=True, height=300,
    )
