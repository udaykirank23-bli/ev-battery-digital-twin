"""Step 4: train and save the FINAL SOC model (R2 setup) on all cells.

R2 features: current_abs, time_s, soh, dV, dT
  dV, dT = voltage / temperature minus the same cell's own early-life average at the same
           elapsed time (first N_REF discharge cycles of that cell).

The saved bundle also contains the helper settings (GRID, N_REF) and the per-cell reference
curves, so the digital-twin script can compute dV/dT for any cell the same way.

Run:  python step4_final_soc_r2.py
Needs: pandas numpy scikit-learn joblib
Output (in TWIN\\datasets): final_soc_model.joblib
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "models"))
N_REF = 5
GRID = np.arange(0, 4000, 10.0)
FEATURES = ["current_abs", "time_s", "soh", "dV", "dT"]
TRAIN_STEP = 5


def build_reference(cell_df, n_ref=N_REF):
    """Early-life reference curves V_ref(t), T_ref(t) from a cell's first n_ref discharge cycles."""
    first = sorted(cell_df.cycle_idx.unique())[:n_ref]
    vs, ts = [], []
    for cyc in first:
        c = cell_df[cell_df.cycle_idx == cyc].sort_values("time_s")
        vs.append(np.interp(GRID, c.time_s.values, c.voltage.values))
        ts.append(np.interp(GRID, c.time_s.values, c.temperature.values))
    return {"v_ref": np.mean(vs, axis=0), "t_ref": np.mean(ts, axis=0)}


def add_relative(cell_df, ref):
    out = cell_df.copy()
    out["dV"] = out.voltage.values - np.interp(out.time_s.values, GRID, ref["v_ref"])
    out["dT"] = out.temperature.values - np.interp(out.time_s.values, GRID, ref["t_ref"])
    return out


if __name__ == "__main__":
    src = DATA / "soc_dataset.csv.gz"
    df = pd.read_csv(src).sort_values(["cell_id", "cycle_idx", "time_s"]).reset_index(drop=True)

    refs, parts = {}, []
    for cell, g in df.groupby("cell_id"):
        refs[cell] = build_reference(g)
        parts.append(add_relative(g, refs[cell]))
    df = pd.concat(parts).sort_values(["cell_id", "cycle_idx", "time_s"]).reset_index(drop=True)

    tr = df.iloc[::TRAIN_STEP]
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_depth=8,
                                          random_state=42).fit(tr[FEATURES], tr["soc"])

    # in-sample check only (the honest leave-one-cell-out numbers are in step3_soc_options.csv)
    p = np.clip(model.predict(df[FEATURES]), 0, 1)
    chk = df.assign(abs_err=100 * np.abs(p - df.soc)).groupby("cell_id").abs_err.mean().round(2)
    print("In-sample MAE % per cell (optimistic, trained on these cells):")
    print(chk.to_string())

    joblib.dump({"model": model, "features": FEATURES, "grid": GRID, "n_ref": N_REF,
                 "reference_curves": refs}, DATA / "final_soc_model.joblib")
    print("\nSaved final_soc_model.joblib")