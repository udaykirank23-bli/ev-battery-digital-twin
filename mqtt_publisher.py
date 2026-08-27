"""
EV Battery Digital Twin -- Phase 5: AWS IoT Core publisher
==============================================================
Replays the real NASA battery dataset cycle-by-cycle "as if live,"
running each reading through the trained SOH/RUL models and the
speed-range advisory before publishing to AWS IoT Core over MQTT/TLS.

This mirrors the same pattern used in the solar-fault-detection and
cold-chain-monitor projects: a Python publisher simulates a device
stream since there's no physical EV battery to instrument directly.
"""

import json
import time
import ssl
import pandas as pd
import paho.mqtt.client as mqtt
from sklearn.ensemble import RandomForestRegressor
from dotenv import load_dotenv
import os

from speed_range_advisory import recommend_speed_for_target, BATTERY_CAPACITY_WH

load_dotenv()

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
CSV_PATH = "battery_cycle_level_dataset_CLEAN_FINAL.csv"
CORE_BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
STREAM_BATTERY = "B0018"          # the battery whose cycles we "replay live"
TRAIN_BATTERIES = ["B0005", "B0006", "B0007"]  # trained on the others

AWS_IOT_ENDPOINT = os.getenv("AWS_IOT_ENDPOINT")  # e.g. xxxx-ats.iot.ap-south-1.amazonaws.com
AWS_IOT_PORT = 8883
MQTT_TOPIC = "ev_battery_to_dynamodb"
CLIENT_ID = "ev-battery-twin-01"

CERT_PATH = "certs/certificate.pem.crt"
KEY_PATH = "certs/private.pem.key"
ROOT_CA_PATH = "certs/AmazonRootCA1.pem"

PUBLISH_INTERVAL_SEC = 2   # seconds between simulated readings (tune down/up as needed)

# Speed advisory scenario applied to every reading, for demo purposes
TARGET_SOC_PCT = 20
TARGET_TIME_H = 2.0


# ---------------------------------------------------------------------
# TRAIN MODELS (same approach validated in Phase 2)
# ---------------------------------------------------------------------
def train_models(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df[df["battery_id"].isin(CORE_BATTERIES)].sort_values(
        ["battery_id", "cycle"]
    ).reset_index(drop=True)

    train_df = df[df["battery_id"].isin(TRAIN_BATTERIES)]
    features = ["voltage", "temperature", "cycle"]

    soh_model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    soh_model.fit(train_df[features], train_df["soh"])

    rul_model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    rul_model.fit(train_df[features], train_df["rul"])

    stream_df = df[df["battery_id"] == STREAM_BATTERY].sort_values("cycle").reset_index(drop=True)
    return soh_model, rul_model, stream_df, features


# ---------------------------------------------------------------------
# MQTT SETUP
# ---------------------------------------------------------------------
def build_mqtt_client():
    client = mqtt.Client(client_id=CLIENT_ID)
    client.tls_set(
        ca_certs=ROOT_CA_PATH,
        certfile=CERT_PATH,
        keyfile=KEY_PATH,
        tls_version=ssl.PROTOCOL_TLSv1_2,
    )
    client.connect(AWS_IOT_ENDPOINT, AWS_IOT_PORT, keepalive=60)
    return client


# ---------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------
def build_payload(row, soh_model, rul_model, features, current_soc_pct=70):
    """
    Builds one telemetry payload: real sensor values + model predictions
    + a live speed/range recommendation, all for this single cycle.
    """
    X = pd.DataFrame([[row[f] for f in features]], columns=features)
    predicted_soh_pct = float(soh_model.predict(X)[0]) * 100
    predicted_rul_cycles = float(rul_model.predict(X)[0])

    advisory = recommend_speed_for_target(
        current_soc_pct=current_soc_pct,
        target_soc_pct=TARGET_SOC_PCT,
        target_time_h=TARGET_TIME_H,
        battery_capacity_wh=BATTERY_CAPACITY_WH,
        soh_pct=predicted_soh_pct,
    )

    payload = {
        "battery_id": STREAM_BATTERY,
        "cycle": int(row["cycle"]),
        "timestamp": int(time.time()),
        "voltage": round(float(row["voltage"]), 4),
        "temperature": round(float(row["temperature"]), 2),
        "actual_soh_pct": round(float(row["soh"]) * 100, 2),
        "predicted_soh_pct": round(predicted_soh_pct, 2),
        "actual_rul_cycles": int(row["rul"]),
        "predicted_rul_cycles": round(predicted_rul_cycles, 1),
        "speed_advisory": advisory,
    }
    return payload


def run_publisher(dry_run: bool = False):
    print("Training models...")
    soh_model, rul_model, stream_df, features = train_models(CSV_PATH)
    print(f"Streaming {len(stream_df)} cycles from {STREAM_BATTERY}...")

    client = None
    if not dry_run:
        client = build_mqtt_client()
        client.loop_start()

    for _, row in stream_df.iterrows():
        payload = build_payload(row, soh_model, rul_model, features)
        payload_json = json.dumps(payload)

        if dry_run:
            print(payload_json)
        else:
            result = client.publish(MQTT_TOPIC, payload_json, qos=1)
            status = "OK" if result.rc == mqtt.MQTT_ERR_SUCCESS else f"FAILED ({result.rc})"
            print(f"Cycle {payload['cycle']}: published [{status}] SOH={payload['predicted_soh_pct']}%")

        time.sleep(PUBLISH_INTERVAL_SEC)

    if client:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    import sys
    dry_run = "--dry-run" in sys.argv
    run_publisher(dry_run=dry_run)
