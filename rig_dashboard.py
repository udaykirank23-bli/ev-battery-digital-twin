"""Live dashboard server for the battery rig.  Open http://localhost:8000

Sources
  python rig_dashboard.py                                   live from AWS DynamoDB (newest test, discharge or charge)
  python rig_dashboard.py --csv FILE                        replay a saved test at real speed (discharge or charge CSV)
  python rig_dashboard.py --csv FILE --speed 30             replay 30x faster
  python rig_dashboard.py --csv FILE --follow               follow a CSV that is still being written
Options
  --no-ml        do not load the NASA SOC model
  --cell B0018   NASA reference cell used for the model's reference curve
  --soh 1.0      SOH value fed to the NASA SOC model as a feature

Live mode reads two DynamoDB partitions: RIG_live (discharge) and RIG_charge (charge) and shows whichever
test is newest. The page says whether the battery is CHARGING, DISCHARGING or RESTING.
Needs rig_twin_engine.py and rig_dashboard.html in the same folder.
"""
import argparse
import json
import math
import os
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rig_twin_engine import (Twin, ocv_to_soc, REGION, TABLE, DEVICE_ID, Q_REF_AH, R0_OHM, I_ON_A)

# ===================== CONFIG =====================
PORT       = 8000
DATA       = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "models")   # folder with final_soc_model.joblib
CHARGE_DEVICE_ID = "RIG_charge"   # DynamoDB partition written by charge_to_cloud.py
LOOKBACK_H = 6       # AWS mode: look this far back when the dashboard starts
MIN_DSOC   = 15      # SOC points that must be used before the SOH range is shown
EMA        = 0.03    # smoothing of the load-corrected SOC used for the live SOH
HERE       = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HEADER        = ["time_s", "voltage_V", "current_A", "temp_C", "ah_out", "soc_est_pct", "state"]
DEFAULT_HEADER_CHARGE = ["time_s", "voltage_V", "current_A", "temp_C", "ah_in", "state"]
# ==================================================


# ---------------- NASA SOC model (best effort: shows the reason if it cannot be used) ----------------
def load_ml(cell):
    import joblib
    b = joblib.load(os.path.join(DATA, "final_soc_model.joblib"))
    if not isinstance(b, dict):
        raise RuntimeError("model file is not a dict with 'model' and 'features'")
    model = next((b[k] for k in ("model", "pipeline", "estimator") if k in b), None)
    feats = b.get("features")
    if model is None or not feats:
        raise RuntimeError("model file has no 'model'/'features' entry, keys: " + ", ".join(map(str, b.keys())))
    ref = (b.get("reference_curves") or {}).get(cell)
    if ref is None:
        raise RuntimeError(f"no reference curve for {cell}")
    grid = np.asarray(b.get("grid", np.arange(len(ref["v_ref"]))), dtype=float)
    return {"model": model, "feats": list(feats), "grid": grid,
            "v_ref": np.asarray(ref["v_ref"], dtype=float), "t_ref": np.asarray(ref["t_ref"], dtype=float)}


def ml_feature_row(ml, time_s, v, i, temp, soh):
    t = temp if temp == temp else 25.0
    d = {"time_s": time_s, "voltage": v, "current_abs": i, "temperature": t, "soh": soh,
         "dV": v - float(np.interp(time_s, ml["grid"], ml["v_ref"])),
         "dT": t - float(np.interp(time_s, ml["grid"], ml["t_ref"]))}
    missing = [f for f in ml["feats"] if f not in d]
    if missing:
        raise RuntimeError("model needs features this rig cannot supply: " + ", ".join(missing))
    return d


def ml_predict(ml, feat_rows):
    import pandas as pd
    X = pd.DataFrame(feat_rows)[ml["feats"]]
    # the NASA SOC model outputs a fraction (0 to 1); the dashboard shows percent
    return np.clip(100.0 * np.asarray(ml["model"].predict(X), dtype=float), 0, 100)


# ---------------- state ----------------
class Store:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.args = args
        self.source = "aws" if not args.csv else "csv"
        self.live_source = (not args.csv) or args.follow
        self.ml, self.ml_err = None, ""
        self.link = {"ok": None, "error": ""}
        self.newest_ts = 0.0
        self.reset(None)

    def reset(self, test_id, kind="discharge"):
        self.test_id, self.kind, self.twin, self.rows = test_id, kind, Twin(), []
        self.last_rx, self.seen = 0.0, set()
        self.ema = self.soc_c0 = None
        self.r0, self.prev_loaded = R0_OHM, False
        self.soh_live, self.final, self.start = None, None, None
        self.ml_done = 0

    def add(self, r):
        if self.kind == "charge":
            self.add_charge(r)
            return
        out = self.twin.update(r)
        i, v = r["current"], r["voltage"]
        loaded = i > I_ON_A
        if loaded:
            if not self.prev_loaded and self.twin.rest_v:      # load just switched on: voltage step gives r0
                est = (self.twin.rest_v[-1] - v) / i
                if 0.03 <= est <= 0.5:
                    self.r0 = est
            sc = ocv_to_soc(v + i * self.r0)                    # load-corrected SOC
            self.ema = sc if self.ema is None else self.ema + EMA * (sc - self.ema)
            if self.soc_c0 is None:
                self.soc_c0 = sc
            d = self.soc_c0 - self.ema
            if d >= MIN_DSOC and r["ah_out"] > 0:
                self.soh_live = min(120.0, 100.0 * (r["ah_out"] / (d / 100.0)) / Q_REF_AH)
        self.prev_loaded = loaded
        if self.twin.soc0 is not None:
            self.start = {"ocv": self.twin.ocv0, "soc": self.twin.soc0}
        if self.twin.finished and self.twin.report:
            rep = self.twin.report
            if rep["soh"] is not None:
                self.final = {"percent": rep["soh"], "capacity_ah": rep["ah"] / (rep["soc0"] / 100.0), "note": ""}
            else:
                self.final = {"percent": None, "capacity_ah": None, "note": rep["note"]}
        self.rows.append({"t": r["time_s"], "v": v, "i": i, "temp": r["temp"], "ah": r["ah_out"],
                          "soc": out["soc_pct"], "ml": None, "state": r.get("state", "")})
        self.last_rx = time.time()

    def add_charge(self, r):
        """Charging: the physics SOC reads the voltage with the charging-current rise removed."""
        v, i = r["voltage"], r["current"]
        soc = ocv_to_soc(v - max(i, 0.0) * R0_OHM)
        if self.start is None:
            self.start = {"ocv": v, "soc": soc}
        self.rows.append({"t": r["time_s"], "v": v, "i": i, "temp": r["temp"], "ah": r["ah_out"],
                          "soc": round(soc, 1), "ml": None, "state": r.get("state", "")})
        self.last_rx = time.time()

    def fill_ml(self):
        if self.ml is None:
            return
        new = self.rows[self.ml_done:]
        if not new:
            return
        if self.kind == "charge":                      # the NASA SOC model was trained on discharges only
            self.ml_done = len(self.rows)
            return
        try:
            feats = [ml_feature_row(self.ml, x["t"], x["v"], x["i"], x["temp"], self.args.soh) for x in new]
            for x, p in zip(new, ml_predict(self.ml, feats)):
                x["ml"] = round(float(p), 1)
        except Exception as e:
            self.ml, self.ml_err = None, str(e)
        self.ml_done = len(self.rows)

    def snapshot(self):
        with self.lock:
            rows = self.rows
            last = rows[-1] if rows else None
            charging = self.kind == "charge"
            if not rows:
                mode = "NO DATA"
            elif not charging and self.twin.finished:
                mode = "FINISHED"
            elif self.live_source and time.time() - self.last_rx > 5:
                mode = "NO DATA"
            elif last["i"] > I_ON_A:
                mode = "CHARGING" if charging else "DISCHARGING"
            else:
                mode = "RESTING"
            live = None
            if last:
                live = {"soc_pct": last["soc"], "soc_ml": last["ml"], "voltage": last["v"], "current": last["i"],
                        "temp": last["temp"], "ah": last["ah"], "power": last["v"] * last["i"],
                        "time_s": last["t"]}
            alarms = []
            if last:
                if charging:
                    if last["state"] == "STOP_NOW":
                        alarms.append({"level": "CRITICAL", "text": "UNPLUG THE CHARGER NOW"})
                    elif last["v"] >= 4.30:
                        alarms.append({"level": "CRITICAL", "text": "cell at 4.30 V or higher"})
                    if last["temp"] == last["temp"] and last["temp"] >= 45:
                        alarms.append({"level": "CRITICAL", "text": "temperature 45 C or higher"})
                else:
                    loaded = last["i"] > I_ON_A
                    if last["state"] == "STOP_NOW":
                        alarms.append({"level": "CRITICAL", "text": "TURN THE LOAD SWITCH OFF NOW"})
                    elif loaded and last["v"] <= 2.75:
                        alarms.append({"level": "CRITICAL", "text": "cell at 2.75 V or lower"})
                    elif loaded and last["v"] < 3.0:
                        alarms.append({"level": "WARNING", "text": "cell below 3.0 V"})
                    if last["temp"] == last["temp"]:
                        if last["temp"] >= 50:
                            alarms.append({"level": "CRITICAL", "text": "temperature 50 C or higher"})
                        elif last["temp"] >= 45:
                            alarms.append({"level": "WARNING", "text": "temperature 45 C or higher"})
            return clean({
                "mode": mode, "kind": self.kind, "test_id": self.test_id, "source": self.source,
                "link": dict(self.link), "samples": len(rows), "q_ref": Q_REF_AH, "live": live,
                "start": self.start,
                "soh": {"live": self.soh_live, "final": self.final},
                "ml": {"ok": self.ml is not None, "error": self.ml_err},
                "alarms": alarms})


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


# ---------------- sources ----------------
def aws_loop(store):
    import boto3
    from boto3.dynamodb.conditions import Key
    start_ts = int((time.time() - LOOKBACK_H * 3600) * 1000)
    parts = ((DEVICE_ID, "discharge"), (CHARGE_DEVICE_ID, "charge"))
    last_ts = {dev: start_ts for dev, _ in parts}
    table = None
    while True:
        try:
            if table is None:
                table = boto3.resource("dynamodb", region_name=REGION).Table(TABLE)
            items = []
            for dev, kind in parts:
                kw = {"KeyConditionExpression": Key("device_id").eq(dev) & Key("timestamp").gt(last_ts[dev] - 10000),
                      "ScanIndexForward": True, "ConsistentRead": True}
                got = []
                while True:
                    resp = table.query(**kw)
                    got.extend(resp.get("Items", []))
                    if "LastEvaluatedKey" not in resp:
                        break
                    kw["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
                got = [{k: float(v) if isinstance(v, Decimal) else v for k, v in it.items()} for it in got]
                for it in got:
                    it["_kind"] = kind
                items.extend(got)
                if got:
                    last_ts[dev] = max(last_ts[dev], int(max(it["timestamp"] for it in got)))
            with store.lock:
                store.link = {"ok": True, "error": ""}
                if items:
                    newest = max(items, key=lambda it: it["timestamp"])
                    target = (newest["_kind"], newest.get("test_id"))
                    # switch to a different test only when it really is newer than what is on screen
                    if target != (store.kind, store.test_id) and newest["timestamp"] > store.newest_ts:
                        store.reset(target[1], target[0])
                    cur = (store.kind, store.test_id)
                    for it in sorted(items, key=lambda x: x["timestamp"]):
                        if (it["_kind"], it.get("test_id")) != cur or it.get("seq") in store.seen:
                            continue
                        store.seen.add(it.get("seq"))
                        store.newest_ts = max(store.newest_ts, it["timestamp"])
                        if it["_kind"] == "charge":
                            store.add({"time_s": it["time_s"], "voltage": it["voltage"], "current": it["current_chg"],
                                       "temp": it.get("temperature", float("nan")), "ah_out": it["ah_in"],
                                       "state": it.get("state", "")})
                        else:
                            store.add({"time_s": it["time_s"], "voltage": it["voltage"], "current": it["current_abs"],
                                       "temp": it.get("temperature", float("nan")), "ah_out": it["ah_out"],
                                       "state": it.get("state", "")})
                    store.fill_ml()
        except Exception as e:
            with store.lock:
                store.link = {"ok": False, "error": str(e)[:150]}
            table = None
        time.sleep(2)


def csv_loop(store, path, follow, speed):
    name = os.path.splitext(os.path.basename(path))[0]
    is_charge_name = os.path.basename(path).lower().startswith("charge_test")
    with store.lock:
        store.reset(name, "charge" if is_charge_name else "discharge")
        store.link = {"ok": True, "error": ""}
    prev_t, header = None, None
    try:
        f = open(path, newline="")
    except OSError as e:
        with store.lock:
            store.link = {"ok": False, "error": str(e)}
        return
    with f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line or not line.endswith("\n"):
                if follow:
                    f.seek(pos)
                    time.sleep(0.5)
                    continue
                if not line:
                    break
            parts = line.strip().split(",")
            if parts[0] == "time_s":
                header = parts
                if "ah_in" in header and store.kind != "charge":
                    with store.lock:
                        store.reset(name, "charge")
                        store.link = {"ok": True, "error": ""}
                continue
            if header is None:                      # file saved without a header row: assume the standard columns
                header = DEFAULT_HEADER_CHARGE if store.kind == "charge" else DEFAULT_HEADER
            try:
                d = dict(zip(header, parts))
                r = {"time_s": float(d["time_s"]), "voltage": float(d["voltage_V"]),
                     "current": float(d["current_A"]), "temp": float(d["temp_C"]),
                     "ah_out": float(d["ah_in"] if "ah_in" in d else d["ah_out"]), "state": d.get("state", "")}
            except (ValueError, KeyError):
                continue
            if not follow and speed > 0 and prev_t is not None:
                time.sleep(min(1.0, max(0.0, r["time_s"] - prev_t) / speed))
            prev_t = r["time_s"]
            with store.lock:
                store.add(r)
                store.fill_ml()


# ---------------- web server ----------------
def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/state"):
                body, ctype = json.dumps(store.snapshot()).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                try:
                    with open(os.path.join(HERE, "rig_dashboard.html"), "rb") as f:
                        body, ctype = f.read(), "text/html; charset=utf-8"
                except OSError:
                    self.send_error(404, "rig_dashboard.html not found next to rig_dashboard.py")
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="replay this saved test CSV instead of reading AWS")
    ap.add_argument("--follow", action="store_true", help="CSV mode: keep following a file that is still growing")
    ap.add_argument("--speed", type=float, default=1.0, help="CSV replay speed multiplier (default 1)")
    ap.add_argument("--no-ml", action="store_true", help="do not load the NASA SOC model")
    ap.add_argument("--cell", default="B0018", help="NASA reference cell for the SOC model")
    ap.add_argument("--soh", type=float, default=1.0, help="SOH feature value for the SOC model")
    args = ap.parse_args()

    store = Store(args)
    if not args.no_ml:
        try:
            store.ml = load_ml(args.cell)
            print("NASA SOC model ready.")
        except Exception as e:
            store.ml_err = str(e)
            print(f"NASA SOC model not used: {e}")

    target = (lambda: csv_loop(store, args.csv, args.follow, args.speed)) if args.csv else (lambda: aws_loop(store))
    threading.Thread(target=target, daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(store))
    print(f"Dashboard: http://localhost:{PORT}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()