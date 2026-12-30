"""Step 2: final SOH -> RUL pipeline with the chosen settings, tested honestly.

Settings (from the experiments):
  SOH : gradient boosting, "relative" features (each charge/discharge/impedance feature divided by the
        cell's own early-life median), no cycle number                       (V5)
  RUL : same style, also no cycle number                                      (V5)
  SOC : keep the GBM already trained (train_soc_gbm.py)

Honest test, leave-one-cell-out:
  - the SOH model never sees the held-out cell,
  - the RUL model is trained on the other cells' TRUE SOH,
  - for the held-out cell the RUL model is fed three versions of SOH:
        true          : the real SOH (optimistic - what the earlier RUL scores used)
        pred_raw      : SOH predicted by the SOH model
        pred_smooth3  : predicted SOH smoothed with a causal 3-cycle average

Run:  python step2_final_pipeline.py
Needs: pandas numpy scikit-learn joblib
Output (in TWIN\\datasets\\experiments): pipeline_results.csv, pipeline_predictions.csv
Output (in TWIN\\datasets):               final_soh_model.joblib, final_rul_model.joblib
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

DATA = Path(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "models"))
OUT = DATA / "experiments"
OUT.mkdir(exist_ok=True)
N_BASE = 5


def gbm(depth):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=depth,
                                         l2_regularization=1.0, random_state=42)


def add_relative(df, rel_cols):
    for c in rel_cols:
        ref = df.groupby("cell_id")[c].transform(lambda s: s.iloc[:N_BASE].median())
        df[c + "_rel"] = df[c] / ref.replace(0, np.nan)
    return df


def slope(x):
    return np.polyfit(np.arange(len(x)), x, 1)[0]


def soh_history_features(s, soh_col):
    """Recreate the RUL dataset's SOH-derived columns from a SOH series (one cell, sorted by cycle)."""
    out = pd.DataFrame({"cycle_idx": s.cycle_idx.values})
    v = pd.Series(s[soh_col].values)
    out["soh"] = v.values
    out["soh_lag1"] = v.shift(1).values
    out["soh_mean_last5"] = v.rolling(5, min_periods=1).mean().values
    out["soh_slope_last10"] = v.rolling(10, min_periods=3).apply(slope, raw=True).values
    return out


# ---------------- data and feature lists ----------------
soh = pd.read_csv(DATA / "soh_dataset.csv").sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)
rul = pd.read_csv(DATA / "rul_dataset.csv").sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)

soh_base = [c for c in soh.columns if c not in ("cell_id", "soh", "capacity_ah")]
soh_rel_cols = [c for c in soh_base if c.startswith(("dis_", "chg_"))] + ["re", "rct"]
soh = add_relative(soh, soh_rel_cols)
SOH_FEATS = [c for c in soh_base if c not in soh_rel_cols and c != "cycle_idx"] + [c + "_rel" for c in soh_rel_cols]

rul_base = [c for c in rul.columns if c not in ("cell_id", "rul_cycles", "eol_cycle", "capacity_ah")]
rul_rel_cols = [c for c in rul_base if c.startswith(("dis_", "chg_"))] + ["re", "rct"]
rul = add_relative(rul, rul_rel_cols)
RUL_FEATS = [c for c in rul_base if c not in rul_rel_cols and c != "cycle_idx"] + [c + "_rel" for c in rul_rel_cols]
SOH_DERIVED = ["soh", "soh_lag1", "soh_mean_last5", "soh_slope_last10"]

print("SOH features:", SOH_FEATS)
print("RUL features:", RUL_FEATS)

# ---------------- leave-one-cell-out pipeline test ----------------
rows, preds = [], []
for cell in sorted(soh.cell_id.unique()):
    s_tr, s_te = soh[soh.cell_id != cell], soh[soh.cell_id == cell].copy()
    soh_model = gbm(6).fit(s_tr[SOH_FEATS], s_tr["soh"])
    s_te["soh_pred"] = np.clip(soh_model.predict(s_te[SOH_FEATS]), 0, 1.3)
    s_te["soh_pred_smooth3"] = s_te["soh_pred"].rolling(3, min_periods=1).mean()
    soh_mae = mean_absolute_error(s_te["soh"], s_te["soh_pred"])

    row = dict(cell_id=cell, SOH_MAE=soh_mae)
    pred_frame = s_te[["cycle_idx", "soh", "soh_pred"]].rename(columns={"soh": "soh_true"})

    r_te = rul[rul.cell_id == cell]
    if len(r_te):                               # B0036 never reaches end of life -> no RUL rows
        r_tr = rul[rul.cell_id != cell]
        rul_model = gbm(5).fit(r_tr[RUL_FEATS], r_tr["rul_cycles"])
        variants = {"true": r_te}
        for name, col in (("pred_raw", "soh_pred"), ("pred_smooth3", "soh_pred_smooth3")):
            h = soh_history_features(s_te, col)
            variants[name] = r_te.drop(columns=SOH_DERIVED).merge(h, on="cycle_idx", how="left")
        for name, frame in variants.items():
            p = np.clip(rul_model.predict(frame[RUL_FEATS]), 0, None)
            row[f"RUL_MAE_{name}"] = mean_absolute_error(frame["rul_cycles"], p)
            pred_frame = pred_frame.merge(
                pd.DataFrame({"cycle_idx": frame["cycle_idx"].values, f"rul_pred_{name}": p,
                              "rul_true": frame["rul_cycles"].values}),
                on="cycle_idx", how="left", suffixes=("", "_dup"))
            if "rul_true_dup" in pred_frame:
                pred_frame = pred_frame.drop(columns="rul_true_dup")
    rows.append(row)
    pred_frame.insert(0, "cell_id", cell)
    preds.append(pred_frame)
    print("done", cell)

res = pd.DataFrame(rows).set_index("cell_id")
res.to_csv(OUT / "pipeline_results.csv")
pd.concat(preds).to_csv(OUT / "pipeline_predictions.csv", index=False)
print("\nMAE per held-out cell (SOH in SOH units, RUL in cycles):")
print(res.round(3).to_string())
print("\nMean over cells:")
print(res.mean().round(3).to_string())

# ---------------- final models on all cells ----------------
final_soh = gbm(6).fit(soh[SOH_FEATS], soh["soh"])
final_rul = gbm(5).fit(rul[RUL_FEATS], rul["rul_cycles"])
joblib.dump({"model": final_soh, "features": SOH_FEATS, "rel_cols": soh_rel_cols, "n_base": N_BASE},
            DATA / "final_soh_model.joblib")
joblib.dump({"model": final_rul, "features": RUL_FEATS, "rel_cols": rul_rel_cols, "n_base": N_BASE},
            DATA / "final_rul_model.joblib")
print("\nSaved final_soh_model.joblib and final_rul_model.joblib")