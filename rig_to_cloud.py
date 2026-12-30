"""Reads the Arduino over USB, saves every reading to a CSV, sends it to AWS IoT Core,
and (optionally) publishes it on an OPC UA server.

Run from the folder that holds certs/ :
    python rig_to_cloud.py          (port COM3)
    python rig_to_cloud.py COM5     (another port)
Close the Arduino IDE Serial Monitor first: only one program can use the port.

The CSV is written and flushed first, so the readings are safe even if AWS fails.
If AWS cannot be reached, the script keeps going and saves the CSV only.

OPC UA (optional): needs  pip install asyncua  and the file opcua_twin.py in the same folder.
Server address: opc.tcp://localhost:4840/battery_twin/  (anonymous, no security: local demo only).
If it cannot start, the script carries on with the CSV and AWS as before.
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

try:
    from opcua_twin import OpcUaTwin     # optional OPC UA server (needs: pip install asyncua)
except Exception as e:
    OpcUaTwin = None
    print(f"OPC UA add-on not loaded ({e})")

# ===================== CONFIG =====================
PORT      = "COM3"
BAUD      = 115200
ENDPOINT  = "YOUR-ENDPOINT-ats.iot.ap-south-1.amazonaws.com"
CLIENT_ID = "battery_twin_01"          # only one program may connect with this ID at a time
TOPIC     = "battery/telemetry"
CERT      = "certs/device.pem.crt"
KEY       = "certs/private.pem.key"
ROOT_CA   = "certs/AmazonRootCA1.pem"
DEVICE_ID = "RIG_live"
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
    out_file = os.path.abspath(f"battery_test_{test_id}.csv")

    print(f"Opening {port} ...")
    try:
        ser = serial.Serial(port, BAUD, timeout=1)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\nClose the Serial Monitor and check the port name.")
    time.sleep(2)

    aws = AwsLink()
    aws.connect()

    opc = OpcUaTwin() if OpcUaTwin else None     # OPC UA server (optional)
    if opc:
        opc.start(test_id)

    input("Cell fully charged and load switch OFF? Press Enter to start. ")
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
                    t_s, v, i, temp, ah, soc = (float(x) for x in parts[:6])
                except ValueError:
                    continue
                seq += 1
                ts = max(int(time.time() * 1000), last_ts + 1)   # unique, increasing: it is the table's sort key
                last_ts = ts
                payload = {"device_id": DEVICE_ID, "timestamp": ts, "test_id": test_id, "seq": seq,
                           "state": parts[6] if len(parts) > 6 else "", "time_s": t_s,
                           "voltage": v, "current_abs": i, "ah_out": ah, "soc_arduino_pct": soc}
                if temp == temp:               # leave temperature out when the probe gives nan
                    payload["temperature"] = temp
                aws.publish(payload)
                if opc:                        # OPC UA values (never stops the CSV or AWS if it fails)
                    opc.update_discharge(t_s, v, i, temp, ah, parts[6] if len(parts) > 6 else "")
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
    if opc:
        opc.stop()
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