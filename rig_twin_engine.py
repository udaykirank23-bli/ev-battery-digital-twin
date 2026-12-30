"""Twin engine for the battery rig: estimates SOC and SOH from the logged readings.

Reads either
  * live data from DynamoDB (partition "RIG_live", sent by rig_to_cloud.py), or
  * a CSV saved by rig_to_cloud.py   (--csv file.csv)

SOC : the cell's resting voltage gives the starting SOC (generic Li-ion OCV table), then the
      measured charge (Ah) is subtracted.  Approximate: about +-5 to 10 % SOC.
SOH : at the end of a full discharge to 2.7 V,
        capacity = Ah delivered / (starting SOC / 100),   SOH = capacity / Q_REF_AH.
      Shown as a band (80-100 / 60-80 / below 60). Needs a start above about 25 % SOC.

Usage:  python rig_twin_engine.py                       live from DynamoDB (newest test, last 10 min)
        python rig_twin_engine.py --test-id 20261118_213000
        python rig_twin_engine.py --csv battery_test_20261118_213000.csv
Needs:  numpy   (boto3 only for the DynamoDB mode)
"""
import argparse
import csv
import sys
import time
from decimal import Decimal

import numpy as np

# ===================== CONFIG =====================
REGION    = "ap-south-1"
TABLE     = "BatteryTelemetry"
DEVICE_ID = "RIG_live"
Q_REF_AH  = 2.2        # reference capacity: label value, or your own first measured capacity
R0_OHM    = 0.10       # assumed internal resistance; only used if the cell was loaded with no rest readings
V_CUTOFF  = 2.7
I_ON_A    = 0.05
# ==================================================

# Generic Li-ion cell, resting voltage (V) -> SOC (%). Approximate, not specific to your cell.
OCV_V   = np.array([3.00, 3.30, 3.50, 3.60, 3.67, 3.72, 3.78, 3.83, 3.90, 3.98, 4.08, 4.18])
OCV_SOC = np.array([0,    5,    10,   20,   30,   40,   50,   60,   70,   80,   90,   100])


def ocv_to_soc(v):
    return float(np.interp(v, OCV_V, OCV_SOC))


def band(soh):
    return "80-100 % (healthy)" if soh >= 80 else "60-80 % (aged)" if soh >= 60 else "below 60 % (worn)"


class Twin:
    def __init__(self):
        self.rest_v, self.soc0, self.ocv0 = [], None, None
        self.vmin, self.finished, self.report = 99.0, False, None

    def update(self, r):
        v, i, ah = r["voltage"], r["current"], r["ah_out"]
        loaded = i > I_ON_A
        self.vmin = min(self.vmin, v) if loaded else self.vmin
        if self.soc0 is None:
            if not loaded:                                   # cell resting: OCV is the voltage
                self.rest_v.append(v)
                return self._out(r, ocv_to_soc(v), "rest")
            last = self.rest_v[-10:]
            self.ocv0 = sum(last) / len(last) if last else v + i * R0_OHM
            self.soc0 = ocv_to_soc(self.ocv0)
        soc = max(0.0, self.soc0 - 100.0 * ah / Q_REF_AH)
        out = self._out(r, soc, "discharging")
        if r.get("state") == "STOP_NOW" or (loaded and v <= V_CUTOFF):
            self._finalize(ah)
            out["status"] = "finished"
        return out

    def _out(self, r, soc, status):
        return {"time_s": r["time_s"], "voltage_V": r["voltage"], "current_A": r["current"],
                "temp_C": r["temp"], "ah_out": r["ah_out"], "soc_pct": round(soc, 1), "status": status}

    def _finalize(self, ah):
        self.finished = True
        soh, note = None, ""
        if self.vmin > V_CUTOFF + 0.05:
            note = "Stopped before 2.7 V (for example at 50 C): no SOH estimate."
        elif self.soc0 < 25:
            note = "Started below about 25 % SOC: too little of the capacity was used for a reliable SOH."
        else:
            soh = 100.0 * (ah / (self.soc0 / 100.0)) / Q_REF_AH
        self.report = {"ah": ah, "soc0": self.soc0, "ocv0": self.ocv0, "soh": soh, "note": note}


def csv_rows(path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                yield {"time_s": float(row["time_s"]), "voltage": float(row["voltage_V"]),
                       "current": float(row["current_A"]), "temp": float(row["temp_C"]),
                       "ah_out": float(row["ah_out"]), "state": row["state"]}
            except (ValueError, KeyError):
                continue


def _n(v):
    return float(v) if isinstance(v, Decimal) else v


def aws_rows(args):
    import boto3
    from boto3.dynamodb.conditions import Key
    table = boto3.resource("dynamodb", region_name=REGION).Table(TABLE)
    since_min = 1440 if args.test_id else args.since_min
    last_ts = int((time.time() - since_min * 60) * 1000)
    test_id, seen = args.test_id, set()
    print(f"Reading '{DEVICE_ID}' from DynamoDB table '{TABLE}' (Ctrl+C to stop) ...")
    while True:
        kw = {"KeyConditionExpression": Key("device_id").eq(DEVICE_ID) & Key("timestamp").gt(last_ts),
              "ScanIndexForward": True, "ConsistentRead": True}
        items = []
        while True:
            resp = table.query(**kw)
            items.extend(resp.get("Items", []))
            if "LastEvaluatedKey" not in resp:
                break
            kw["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        items = [{k: _n(v) for k, v in it.items()} for it in items]
        if items:
            last_ts = int(max(it["timestamp"] for it in items))
            if test_id is None:
                test_id = items[-1].get("test_id")
                print(f"Following test_id {test_id}")
            for it in items:
                if it.get("test_id") != test_id or it.get("seq") in seen:
                    continue
                seen.add(it.get("seq"))
                yield {"time_s": it["time_s"], "voltage": it["voltage"], "current": it["current_abs"],
                       "temp": it.get("temperature", float("nan")), "ah_out": it["ah_out"],
                       "state": it.get("state", "")}
        time.sleep(args.poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="saved test CSV; leave out to read live from DynamoDB")
    ap.add_argument("--test-id", help="DynamoDB mode: follow this test_id")
    ap.add_argument("--since-min", type=float, default=10, help="DynamoDB mode: look back this many minutes")
    ap.add_argument("--poll", type=float, default=5, help="DynamoDB mode: seconds between checks")
    args = ap.parse_args()

    twin, results, n = Twin(), [], 0
    source = csv_rows(args.csv) if args.csv else aws_rows(args)
    print(f"{'time_s':>7} {'V':>6} {'A':>6} {'C':>5} {'Ah':>7} {'SOC %':>6}  status")
    try:
        for r in source:
            out = twin.update(r)
            results.append(out)
            n += 1
            if n % 10 == 1 or twin.finished:
                print(f"{out['time_s']:7.0f} {out['voltage_V']:6.3f} {out['current_A']:6.3f} "
                      f"{out['temp_C']:5.1f} {out['ah_out']:7.4f} {out['soc_pct']:6.1f}  {out['status']}")
            if twin.finished:
                break
    except KeyboardInterrupt:
        print("\nStopped.")

    print("\n================ RESULT ================")
    if twin.report is None:
        print("The discharge did not finish, so there is no SOH estimate yet.")
        if results:
            print(f"Latest SOC estimate: {results[-1]['soc_pct']} %")
    else:
        rep = twin.report
        print(f"Starting voltage (rest): {rep['ocv0']:.3f} V  ->  starting SOC about {rep['soc0']:.0f} %")
        print(f"Capacity delivered:      {rep['ah']:.3f} Ah")
        if rep["soh"] is not None:
            print(f"Estimated capacity:      {rep['ah'] / (rep['soc0'] / 100):.3f} Ah   (reference {Q_REF_AH} Ah)")
            print(f"SOH estimate:            about {rep['soh']:.0f} %   ->  your battery health is in the band {band(rep['soh'])}")
            print("Approximate: the starting SOC comes from a generic voltage table.")
        else:
            print(rep["note"])

    if results:
        path = (args.csv[:-4] if args.csv and args.csv.endswith(".csv") else "twin_results") + "_twin.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        print(f"Per-second SOC estimates saved to {path}")


if __name__ == "__main__":
    main()
