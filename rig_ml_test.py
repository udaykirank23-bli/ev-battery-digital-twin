"""Offline check of a saved test against the NASA models. Optional: not needed for the demo.

    python rig_ml_test.py --csv battery_test_20261118_213000.csv
    python rig_ml_test.py --csv FILE --soh 1.0 --cell B0018

* Explains why the NASA SOH model cannot run on this rig (it needs features the rig does not measure).
* Compares the NASA SOC model with the physics SOC.
* Prints the SOH from the measured capacity.
* Saves <csv>_mltest.csv.
Needs rig_twin_engine.py and rig_dashboard.py in the same folder.
"""
import argparse
import csv
import os

import numpy as np

from rig_twin_engine import Twin, csv_rows, I_ON_A, Q_REF_AH, band
import rig_dashboard as rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--soh", type=float, default=1.0, help="SOH feature fed to the SOC model")
    ap.add_argument("--cell", default="B0018")
    args = ap.parse_args()

    rows = list(csv_rows(args.csv))
    if not rows:
        raise SystemExit("No readings in that CSV.")

    # physics twin
    twin, phys = Twin(), []
    for r in rows:
        phys.append(twin.update(r)["soc_pct"])

    # NASA SOH model: explain why it cannot be used
    print("---- NASA SOH model ----")
    try:
        import joblib
        b = joblib.load(os.path.join(rd.DATA, "final_soh_model.joblib"))
        feats = b.get("features") if isinstance(b, dict) else None
        if feats:
            print("It needs these features:", ", ".join(map(str, feats)))
        print("These are per-cycle charge/discharge features and impedance values (Re, Rct) measured on the NASA cells.")
        print("This rig measures voltage, current and temperature only, so the SOH model cannot be fed.")
    except Exception as e:
        print(f"Could not read the SOH model file: {e}")

    # NASA SOC model vs physics
    print("\n---- NASA SOC model vs physics SOC ----")
    ml_soc = None
    try:
        ml = rd.load_ml(args.cell)
        feats = [rd.ml_feature_row(ml, r["time_s"], r["voltage"], r["current"], r["temp"], args.soh) for r in rows]
        ml_soc = rd.ml_predict(ml, feats)
        diff = np.abs(ml_soc - np.array(phys))
        print(f"Mean difference {diff.mean():.1f} SOC points, largest {diff.max():.1f}")
        print(f"At the end: physics {phys[-1]:.1f} %, NASA model {ml_soc[-1]:.1f} %")
        print("A gap is expected: the model was trained on NASA cells, not on this one.")
    except Exception as e:
        print(f"NASA SOC model not used: {e}")

    # SOH from measured capacity
    print("\n---- SOH from the measured capacity ----")
    if twin.report and twin.report["soh"] is not None:
        rep = twin.report
        print(f"Starting SOC about {rep['soc0']:.0f} % (rest voltage {rep['ocv0']:.3f} V)")
        print(f"Capacity delivered {rep['ah']:.3f} Ah; estimated capacity {rep['ah'] / (rep['soc0'] / 100):.3f} Ah "
              f"(reference {Q_REF_AH} Ah)")
        print(f"SOH about {rep['soh']:.0f} %  ->  {band(rep['soh'])}")
    elif twin.report:
        print(twin.report["note"])
    else:
        print("The discharge did not finish in this file, so there is no SOH estimate.")

    path = (args.csv[:-4] if args.csv.endswith(".csv") else args.csv) + "_mltest.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "voltage_V", "current_A", "physics_soc_pct", "nasa_soc_pct"])
        for k, r in enumerate(rows):
            w.writerow([r["time_s"], r["voltage"], r["current"], phys[k],
                        "" if ml_soc is None else round(float(ml_soc[k]), 1)])
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()