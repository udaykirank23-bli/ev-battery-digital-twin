"""Step 9: battery digital-twin demo (RUL now uses Extra Trees) - SOH -> SOC -> RUL on ONE cell, compared with the truth.

Pipeline (all inputs come from the cell's own measurements):
  1. SOH per cycle      : SOH model (relative features, no cycle number)
  2. SOC per discharge  : SOC model (R2 features), fed with the PREDICTED SOH from step 1
  3. RUL per cycle      : RUL model (Extra Trees), fed with features built from the PREDICTED SOH history

Two modes
  default   "holdout": retrains all three models WITHOUT the chosen cell, so the demo is honest.
  --final   loads final_soh_model, final_rul_model_et and final_soc_model (.joblib) (trained on all 7 cells). Use this for a cell the
            models have never seen; for a training cell the numbers will be optimistic.

Run:   python step9_twin_demo_et.py B0007
       python step9_twin_demo_et.py B0007 --final
Needs: pandas numpy scikit-learn joblib (matplotlib optional, for the figure)
Output (in TWIN\\datasets\\experiments): twin_<cell>_<mode>_cycles.csv, twin_<cell>_<mode>.png
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("--final", action="store_true")
ap.add_argument("--data", default=__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "models"))
args = ap.parse_args()
CELL, MODE = args.cell, ("final" if args.final else "holdout")
DATA = Path(args.data)
OUT = DATA / "experiments"
OUT.mkdir(exist_ok=True)

N_BASE, N_REF = 5, 5
GRID = np.arange(0, 4000, 10.0)
SOC_FEATS = ["current_abs", "time_s", "soh", "dV", "dT"]

# ------------------------------------------------------------------ helpers
def gbm(depth):
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=depth,
                                         l2_regularization=1.0, random_state=42)

def rul_et():
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1))

def add_rel(df, cols, start=0, n=N_BASE):
    """Divide each column by the cell's own early-life median (rows start..start+n)."""
    df = df.copy()
    for c in cols:
        ref = df.groupby("cell_id")[c].transform(lambda s: s.iloc[start:start + n].median())
        df[c + "_rel"] = df[c] / ref.replace(0, np.nan)
    return df

def slope(x):
    return np.polyfit(np.arange(len(x)), x, 1)[0]

def soh_history(s, col):
    v = pd.Series(s[col].values)
    return pd.DataFrame({"cycle_idx": s.cycle_idx.values, "soh": v.values,
                         "soh_lag1": v.shift(1).values,
                         "soh_mean_last5": v.rolling(5, min_periods=1).mean().values,
                         "soh_slope_last10": v.rolling(10, min_periods=3).apply(slope, raw=True).values})

def build_reference(cell_df):
    first = sorted(cell_df.cycle_idx.unique())[:N_REF]
    vs, ts = [], []
    for cyc in first:
        c = cell_df[cell_df.cycle_idx == cyc].sort_values("time_s")
        vs.append(np.interp(GRID, c.time_s.values, c.voltage.values))
        ts.append(np.interp(GRID, c.time_s.values, c.temperature.values))
    return {"v_ref": np.mean(vs, axis=0), "t_ref": np.mean(ts, axis=0)}

def add_dv_dt(cell_df, ref):
    out = cell_df.copy()
    out["dV"] = out.voltage.values - np.interp(out.time_s.values, GRID, ref["v_ref"])
    out["dT"] = out.temperature.values - np.interp(out.time_s.values, GRID, ref["t_ref"])
    return out

# ------------------------------------------------------------------ data
soh = pd.read_csv(DATA / "soh_dataset.csv").sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)
rul = pd.read_csv(DATA / "rul_dataset.csv").sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)
soc_path = DATA / "soc_dataset.csv.gz"
soc = pd.read_csv(soc_path if soc_path.exists() else DATA / "soc_dataset.csv") \
        .sort_values(["cell_id", "cycle_idx", "time_s"]).reset_index(drop=True)
if CELL not in set(soh.cell_id):
    raise SystemExit(f"{CELL} not found. Cells: {sorted(soh.cell_id.unique())}")

soh_base = [c for c in soh.columns if c not in ("cell_id", "soh", "capacity_ah")]
soh_rel_cols = [c for c in soh_base if c.startswith(("dis_", "chg_"))] + ["re", "rct"]
SOH_FEATS = [c for c in soh_base if c not in soh_rel_cols and c != "cycle_idx"] + [c + "_rel" for c in soh_rel_cols]
rul_base = [c for c in rul.columns if c not in ("cell_id", "rul_cycles", "eol_cycle", "capacity_ah")]
rul_rel_cols = [c for c in rul_base if c.startswith(("dis_", "chg_"))] + ["re", "rct"]
RUL_FEATS = [c for c in rul_base if c not in rul_rel_cols and c != "cycle_idx"] + [c + "_rel" for c in rul_rel_cols]

soh_r = add_rel(soh, soh_rel_cols)
rul_r = add_rel(rul, rul_rel_cols)

# ------------------------------------------------------------------ models
if MODE == "final":
    soh_model = joblib.load(DATA / "final_soh_model.joblib")["model"]
    rul_model = joblib.load(DATA / "final_rul_model_et.joblib")["model"]
    soc_model = joblib.load(DATA / "final_soc_model.joblib")["model"]
    print(f"[final mode] models trained on all cells - results for {CELL} are optimistic "
          f"if {CELL} was in the training data.")
else:
    print(f"[holdout mode] training SOH, RUL and SOC models WITHOUT {CELL} ...")
    s_tr = soh_r[soh_r.cell_id != CELL]
    soh_model = gbm(6).fit(s_tr[SOH_FEATS], s_tr["soh"])
    r_tr = rul_r[rul_r.cell_id != CELL]
    rul_model = rul_et().fit(r_tr[RUL_FEATS], r_tr["rul_cycles"])
    parts = []
    for cid, g in soc[soc.cell_id != CELL].groupby("cell_id"):
        parts.append(add_dv_dt(g, build_reference(g)))
    soc_tr = pd.concat(parts).iloc[::5]
    soc_model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_depth=8,
                                              random_state=42).fit(soc_tr[SOC_FEATS], soc_tr["soc"])

# ------------------------------------------------------------------ 1. SOH
s = soh_r[soh_r.cell_id == CELL].sort_values("cycle_idx").copy()
s["soh_pred"] = np.clip(soh_model.predict(s[SOH_FEATS]), 0, 1.3)
soh_mae = float(np.abs(s.soh_pred - s.soh).mean())

# ------------------------------------------------------------------ 2. SOC (uses predicted SOH)
c_soc = soc[soc.cell_id == CELL].copy()
c_soc = add_dv_dt(c_soc, build_reference(c_soc))
true_soh_col = c_soc["soh"].values.copy()
c_soc = c_soc.drop(columns="soh").merge(s[["cycle_idx", "soh_pred"]].rename(columns={"soh_pred": "soh"}),
                                        on="cycle_idx", how="left") \
             .sort_values(["cycle_idx", "time_s"]).reset_index(drop=True)
c_soc["soc_pred"] = np.clip(soc_model.predict(c_soc[SOC_FEATS]), 0, 1)
c_soc["abs_err"] = 100 * (c_soc.soc_pred - c_soc.soc).abs()
# same model but with the TRUE soh, for comparison
c_true = c_soc.copy()
c_true["soh"] = soc[soc.cell_id == CELL].sort_values(["cycle_idx", "time_s"])["soh"].values
soc_mae_true_soh = float(100 * np.abs(np.clip(soc_model.predict(c_true[SOC_FEATS]), 0, 1) - c_true.soc).mean())

# ------------------------------------------------------------------ 3. RUL (uses predicted SOH history)
sr = add_rel(soh[soh.cell_id == CELL].sort_values("cycle_idx"), rul_rel_cols, start=2)  # mimics RUL-set reference rows
hist = soh_history(s, "soh_pred")
r = sr.drop(columns="soh").merge(hist, on="cycle_idx", how="left")
r["re_rct_sum"] = r.re + r.rct
r = r.dropna(subset=["soh_slope_last10"]).reset_index(drop=True)
r["rul_pred"] = np.clip(rul_model.predict(r[RUL_FEATS]), 0, None)
truth = rul[rul.cell_id == CELL][["cycle_idx", "rul_cycles"]].rename(columns={"rul_cycles": "rul_true"})
r = r.merge(truth, on="cycle_idx", how="left")
has_rul = r.rul_true.notna().any()

# ------------------------------------------------------------------ report
cyc_soc = c_soc.groupby("cycle_idx").abs_err.mean().rename("soc_mae_pct")
table = s[["cycle_idx", "soh", "soh_pred"]].rename(columns={"soh": "soh_true"}) \
        .merge(r[["cycle_idx", "rul_true", "rul_pred"]], on="cycle_idx", how="left") \
        .merge(cyc_soc, on="cycle_idx", how="left")
table.to_csv(OUT / f"twin_{CELL}_{MODE}_cycles.csv", index=False)

print(f"\n================  DIGITAL TWIN RESULT - {CELL}  ({MODE})  ================")
print(f"SOH : MAE {soh_mae:.4f}  (SOH units; 0.01 = 1 percentage point of health)")
print(f"SOC : MAE {c_soc.abs_err.mean():.2f} %   RMSE {np.sqrt((c_soc.abs_err ** 2).mean()):.2f} %   "
      f"rows with error > 5 %: {100 * (c_soc.abs_err > 5).mean():.1f} %")
print(f"      (same SOC model with the TRUE SOH instead of predicted: MAE {soc_mae_true_soh:.2f} %)")
if has_rul:
    m = r.rul_true.notna()
    print(f"RUL : MAE {np.abs(r.rul_pred[m] - r.rul_true[m]).mean():.1f} cycles over {int(m.sum())} cycles")
    eol = int(truth.cycle_idx.max() + truth.loc[truth.cycle_idx.idxmax(), "rul_true"])
    print(f"      true end-of-life cycle (SOH <= 0.80): {eol}")
    for frac in (0.25, 0.5, 0.75):
        row = r.iloc[(r.cycle_idx - frac * eol).abs().argsort().iloc[0]]
        print(f"      at cycle {int(row.cycle_idx):3d} ({int(frac * 100)}% of life): predicted EOL cycle "
              f"{row.cycle_idx + row.rul_pred:.0f}")
else:
    print("RUL : this cell never reaches SOH 0.80 in the data, so there is no true RUL to compare. "
          "Predictions are still in the CSV.")
print(f"\nPer-cycle table saved: twin_{CELL}_{MODE}_cycles.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax[0, 0].plot(s.cycle_idx, s.soh, label="true")
    ax[0, 0].plot(s.cycle_idx, s.soh_pred, label="predicted")
    ax[0, 0].axhline(0.8, color="gray", ls="--", lw=1)
    ax[0, 0].set(title=f"{CELL}: SOH (MAE {soh_mae:.3f})", xlabel="cycle", ylabel="SOH")
    ax[0, 0].legend()
    cycles = sorted(c_soc.cycle_idx.unique())
    for k, color in zip((0, len(cycles) // 2, len(cycles) - 1), ("tab:green", "tab:orange", "tab:red")):
        g = c_soc[c_soc.cycle_idx == cycles[k]]
        ax[0, 1].plot(g.time_s, g.soc, color=color, lw=1)
        ax[0, 1].plot(g.time_s, g.soc_pred, color=color, ls="--", lw=1, label=f"cycle {cycles[k]}")
    ax[0, 1].set(title=f"{CELL}: SOC, early / mid / late (solid = true, dashed = predicted)",
                 xlabel="time [s]", ylabel="SOC")
    ax[0, 1].legend()
    if has_rul:
        m = r.rul_true.notna()
        ax[1, 0].plot(r.cycle_idx[m], r.rul_true[m], label="true")
        ax[1, 0].plot(r.cycle_idx[m], r.rul_pred[m], label="predicted")
        ax[1, 0].set(title=f"{CELL}: RUL", xlabel="cycle", ylabel="cycles remaining")
        ax[1, 0].legend()
    else:
        ax[1, 0].plot(r.cycle_idx, r.rul_pred)
        ax[1, 0].set(title=f"{CELL}: predicted RUL (no ground truth)", xlabel="cycle", ylabel="cycles remaining")
    ax[1, 1].plot(cyc_soc.index, cyc_soc.values)
    ax[1, 1].set(title=f"{CELL}: SOC error per discharge cycle", xlabel="cycle", ylabel="MAE [%]")
    plt.tight_layout()
    plt.savefig(OUT / f"twin_{CELL}_{MODE}.png", dpi=120)
    print(f"Figure saved: twin_{CELL}_{MODE}.png")
except ImportError:
    print("(matplotlib not installed - skipped the figure)")
