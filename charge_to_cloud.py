"""Reads the charge logger over USB, saves every reading to a CSV, and sends it to AWS IoT Core.

Run from the folder that holds certs/ :
    python charge_to_cloud.py          (port COM3)
    python charge_to_cloud.py COM5     (another port)
Close the Arduino IDE Serial Monitor first: only one program can use the port.
Do not run this at the same time as rig_to_cloud.py: they share one client ID.

The CSV is written and flushed first, so the readings are safe even if AWS fails.
Readings go to the DynamoDB partition RIG_charge, separate from the discharge data (RIG_live).
"""
import json
import os
import sys
import time
from datetime import datetime

try:
    import serial
except ImportError:
    sys.exit("pyserial is missing. Install it with:  pip install pyserial")

# ===================== CONFIG =====================
PORT      = "COM3"
BAUD      = 115200
ENDPOINT  = "YOUR-ENDPOINT-ats.iot.ap-south-1.amazonaws.com"
CLIENT_ID = "battery_twin_01"          # only one program may connect with this ID at a time
TOPIC     = "battery/telemetry"
CERT      = "certs/device.pem.crt"
KEY       = "certs/private.pem.key"
ROOT_CA   = "certs/AmazonRootCA1.pem"
DEVICE_ID = "RIG_charge"
# ==================================================


class AwsLink:
    def __init__(self):
        self.ok = False
        self.conn = None
        self.mqtt = None
        self.sent = 0
        self.errors = 0

    def connect(self):
        try:
            for p in (CERT, KEY, ROOT_CA):
                if not os.path.exists(p):
                    raise FileNotFoundError(f"{p} not found (run this from the folder that holds certs/)")
            from awscrt import mqtt
            from awsiot import mqtt_connection_builder
            self.mqtt = mqtt
            self.conn = mqtt_connection_builder.mtls_from_path(
                endpoint=ENDPOINT, cert_filepath=CERT, pri_key_filepath=KEY,
                ca_filepath=ROOT_CA, client_id=CLIENT_ID, clean_session=False, keep_alive_secs=30)
            self.conn.connect().result(timeout=15)
            self.ok = True
            print("AWS: connected")
        except Exception as e:
            print(f"AWS: not available ({e}). Readings will be saved to the CSV only.")

    def publish(self, payload):
        if not self.ok:
            return
        try:
            self.conn.publish(topic=TOPIC, payload=json.dumps(payload),
                              qos=self.mqtt.QoS.AT_LEAST_ONCE)   # returns at once, does not wait
            self.sent += 1
        except Exception:
            self.errors += 1

    def close(self):
        if self.ok:
            try:
                self.conn.disconnect().result(timeout=5)
            except Exception:
                pass


def read_line(ser):
    return ser.readline().decode(errors="replace").strip()


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else PORT
    test_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.abspath(f"charge_test_{test_id}.csv")

    print(f"Opening {port} ...")
    try:
        ser = serial.Serial(port, BAUD, timeout=1)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\nClose the Serial Monitor and check the port name.")
    time.sleep(2)

    aws = AwsLink()
    aws.connect()

    input("Switch on CHARGE and the 5 V adapter NOT yet plugged in? Press Enter to start. ")
    ser.reset_input_buffer()
    ser.write(b"S")

    rows, seq, last_ts = 0, 0, 0
    with open(out_file, "w", newline="") as f:
        try:
            while True:
                line = read_line(ser)
                if not line:
                    continue
                if line.startswith("#"):
                    if line.startswith("#DONE"):
                        break
                    print(line[1:].strip())
                    continue

                f.write(line + "\n")          # CSV first
                f.flush()
                rows += 1
                if rows <= 2 or rows % 10 == 0:
                    print(line)
                if line.startswith("time_s"):  # header row
                    continue

                parts = line.split(",")
                try:
                    t_s, v, i, temp, ah = (float(x) for x in parts[:5])
                except ValueError:
                    continue
                seq += 1
                ts = max(int(time.time() * 1000), last_ts + 1)   # unique, increasing: it is the table's sort key
                last_ts = ts
                payload = {"device_id": DEVICE_ID, "timestamp": ts, "test_id": test_id, "seq": seq,
                           "mode": "CHARGING", "state": parts[5] if len(parts) > 5 else "",
                           "time_s": t_s, "voltage": v, "current_chg": i, "ah_in": ah}
                if temp == temp:               # leave temperature out when the probe gives nan
                    payload["temperature"] = temp
                aws.publish(payload)
        except KeyboardInterrupt:
            print("\nStopping ...")
            ser.write(b"X")
            end = time.time() + 3
            while time.time() < end:
                line = read_line(ser)
                if line.startswith("#DONE"):
                    break
                if line.startswith("#"):
                    print(line[1:].strip())

    time.sleep(1)
    aws.close()
    ser.close()
    readings = max(rows - 1, 0)
    if readings:
        print(f"\nSaved {readings} readings to {out_file}")
        if aws.ok:
            print(f"Sent {aws.sent} readings to AWS ({aws.errors} errors)")
    else:
        os.remove(out_file)
        print("\nNo readings were saved.")


if __name__ == "__main__":
    main()