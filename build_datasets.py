"""Build cleaned SOC / SOH / RUL datasets from the NASA PCoE CSV dataset.

Usage: python3 -I build_datasets.py <cleaned_dataset_dir> <out_dir>

Settings agreed with the user:
  cells   : B0005 B0006 B0007 B0018 (core) + B0033 B0034 B0036 (extra, 24 C)
  SOH     : capacity / cell's own baseline (median of first 3 valid cycles)
  EOL     : SOH <= 0.80 for every cell
"""
import sys, os
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
CELLS = ["B0005", "B0006", "B0007", "B0018", "B0033", "B0034", "B0036"]
EOL_SOH = 0.80
MIN_SAMPLES = 50
CAP_MISMATCH_TOL = 0.15      # metadata capacity vs integrated current
LOW_OUTLIER_FRAC = 0.80      # cap < 0.8 * rolling median -> outlier
HIGH_OUTLIER_FRAC = 1.06     # cap > 1.06 * rolling median -> outlier (isolated spikes)
WARMUP_FRAC = 0.90           # leading cycles below 0.9*max(first 20) are warm-up

trapz = getattr(np, "trapezoid", None) or np.trapz

meta = pd.read_csv(os.path.join(SRC, "metadata.csv"))
for c in ["Capacity", "Re", "Rct"]:
    meta[c] = pd.to_numeric(meta[c], errors="coerce")
meta = meta[meta.battery_id.isin(CELLS)].copy()


def read_ts(fn):
    d = pd.read_csv(os.path.join(SRC, "data", fn))
    return d


def valid_ts(d, vcols):
    """Basic sanity filter on a time series; returns cleaned frame or None."""
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=vcols + ["Time"])
    d = d[(d.Voltage_measured > 1.0) & (d.Voltage_measured < 4.5)]
    d = d[(d.Temperature_measured > -20) & (d.Temperature_measured < 90)]
    d = d.drop_duplicates(subset="Time").sort_values("Time")
    if len(d) < MIN_SAMPLES:
        return None
    return d.reset_index(drop=True)


log = []          # cleaning log rows
soc_parts, soh_rows = [], []

for cell in CELLS:
    g = meta[meta.battery_id == cell].sort_values("test_id").reset_index(drop=True)
    dis = g[g.type == "discharge"].copy()
    dis["cycle_idx"] = np.arange(1, len(dis) + 1)           # raw discharge ordinal
    n_raw = len(dis)

    # ---- per-discharge integrity checks ----
    recs = []
    for _, r in dis.iterrows():
        ts = read_ts(r.filename)
        ts = valid_ts(ts, ["Voltage_measured", "Current_measured", "Temperature_measured"])
        reason = None
        if ts is None:
            reason = "too_few_or_invalid_samples"
        elif not np.isfinite(r.Capacity):
            reason = "missing_capacity"
        else:
            q_int = trapz(np.abs(ts.Current_measured.values), ts.Time.values) / 3600.0
            if q_int <= 0 or abs(q_int - r.Capacity) / max(r.Capacity, 1e-9) > CAP_MISMATCH_TOL:
                reason = "capacity_vs_integral_mismatch"
        recs.append((r, ts, reason))

    ok = [(r, ts) for r, ts, reason in recs if reason is None]
    for r, ts, reason in recs:
        if reason:
            log.append(dict(cell=cell, cycle_idx=r.cycle_idx, filename=r.filename, reason=reason,
                            capacity=r.Capacity))
    caps = pd.Series([r.Capacity for r, _ in ok], index=[r.cycle_idx for r, _ in ok])

    # ---- warm-up trim (leading cycles far below the early plateau) ----
    plateau = caps.iloc[:20].max()
    first_ok = np.argmax(caps.values >= WARMUP_FRAC * plateau)
    for ci in caps.index[:first_ok]:
        log.append(dict(cell=cell, cycle_idx=ci, filename="", reason="warmup_low_capacity",
                        capacity=caps[ci]))
    caps = caps.iloc[first_ok:]
    ok = ok[first_ok:]

    # ---- low-outlier removal vs rolling median ----
    # two passes: wide window first (handles runs of consecutive bad cycles), then narrow
    for win in (21, 9):
        rmed = caps.rolling(win, center=True, min_periods=3).median()
        keep_mask = caps >= LOW_OUTLIER_FRAC * rmed
        if win == 9:   # high-spike check only with the narrow window (avoids trimming real early step-downs)
            keep_mask &= caps <= HIGH_OUTLIER_FRAC * rmed
        for ci in caps.index[~keep_mask.values]:
            log.append(dict(cell=cell, cycle_idx=ci, filename="",
                            reason="low_capacity_outlier" if caps[ci] < rmed[ci] else "high_capacity_outlier",
                            capacity=caps[ci]))
        ok = [x for x, k in zip(ok, keep_mask.values) if k]
        caps = caps[keep_mask]

    baseline = float(np.median(caps.iloc[:3]))
    print(f"{cell}: raw discharges {n_raw}, kept {len(ok)}, baseline {baseline:.3f} Ah")

    # ---- nearest preceding impedance (Re, Rct) and preceding charge ----
    imp = g[(g.type == "impedance") & g.Re.notna() & g.Rct.notna()][["test_id", "Re", "Rct"]]
    chg = g[g.type == "charge"][["test_id", "filename"]]

    for r, ts in ok:
        cyc = int(r.cycle_idx)
        soh = r.Capacity / baseline
        I = np.abs(ts.Current_measured.values)
        t = ts.Time.values
        V = ts.Voltage_measured.values
        T = ts.Temperature_measured.values

        # -------- SOC rows (coulomb counting, normalised by this cycle's integrated capacity)
        dq = np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3600.0
        q_tot = dq[-1]
        soc = 1.0 - dq / q_tot
        soc_parts.append(pd.DataFrame(dict(
            cell_id=cell, cycle_idx=cyc, time_s=t, voltage=V, current_abs=I, temperature=T,
            soh=soh, soc=soc)))

        # -------- SOH row: discharge-side features (no duration / no capacity integral)
        tn = (t - t[0]) / (t[-1] - t[0])
        def v_at(f): return float(np.interp(f, tn, V))
        row = dict(cell_id=cell, cycle_idx=cyc, capacity_ah=r.Capacity, soh=soh,
                   i_load_mean=float(I[I > 0.3].mean()) if (I > 0.3).any() else float(I.mean()),
                   v_cutoff=float(V.min()),
                   dis_v_start=float(V[0]), dis_v_mean=float(V.mean()),
                   dis_v10=v_at(0.1), dis_v30=v_at(0.3), dis_v50=v_at(0.5),
                   dis_v70=v_at(0.7), dis_v90=v_at(0.9),
                   dis_v_sag=v_at(0.1) - v_at(0.5),
                   dis_t_mean=float(T.mean()), dis_t_max=float(T.max()),
                   dis_dt_peak=float(T.max() - T[0]), dis_t_end=float(T[-1]))

        # impedance (most recent before this discharge)
        ip = imp[imp.test_id < r.test_id]
        if len(ip):
            row.update(re=float(ip.iloc[-1].Re), rct=float(ip.iloc[-1].Rct),
                       imp_age_tests=int(r.test_id - ip.iloc[-1].test_id))
        else:
            row.update(re=np.nan, rct=np.nan, imp_age_tests=np.nan)

        # preceding charge cycle features
        cp = chg[chg.test_id < r.test_id]
        if len(cp):
            cd = valid_ts(read_ts(cp.iloc[-1].filename),
                          ["Voltage_measured", "Current_measured", "Temperature_measured"])
        else:
            cd = None
        if cd is not None:
            ct, cv, cI, cT = cd.Time.values, cd.Voltage_measured.values, np.abs(cd.Current_measured.values), cd.Temperature_measured.values
            def t_reach(vth):
                idx = np.argmax(cv >= vth)
                return float(ct[idx]) if cv.max() >= vth else np.nan
            t38, t40, t419 = t_reach(3.8), t_reach(4.0), t_reach(4.19)
            row.update(chg_t_3p8_to_4p0=t40 - t38, chg_t_4p0_to_4p19=t419 - t40,
                       chg_t_cv=float(ct[-1] - t419) if np.isfinite(t419) else np.nan,
                       chg_t_total=float(ct[-1] - ct[0]),
                       chg_i_cc=float(np.median(cI[cI > 0.5])) if (cI > 0.5).any() else np.nan,
                       chg_t_max=float(cT.max()), chg_dt_peak=float(cT.max() - cT[0]),
                       chg_v_start=float(cv[0]))
        soh_rows.append(row)

# ---------------- assemble ----------------
soc = pd.concat(soc_parts, ignore_index=True)
soh = pd.DataFrame(soh_rows).sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)

# drop SOH rows without charge features (cannot build the main feature set)
before = len(soh)
soh = soh.dropna(subset=["chg_t_total", "chg_t_cv"]).reset_index(drop=True)
print("SOH rows dropped for missing charge features:", before - len(soh))

# ---------------- RUL dataset ----------------
rul_parts, eol_info = [], []
for cell, g in soh.groupby("cell_id"):
    g = g.sort_values("cycle_idx").copy()
    smooth = g.soh.rolling(5, center=True, min_periods=1).median()
    below = g.cycle_idx[smooth <= EOL_SOH]
    if below.empty:
        eol_info.append(dict(cell_id=cell, eol_cycle=np.nan, final_soh=g.soh.iloc[-1],
                             note="never reaches EOL (censored) - excluded from RUL set"))
        continue
    eol = int(below.iloc[0])
    eol_info.append(dict(cell_id=cell, eol_cycle=eol, final_soh=g.soh.iloc[-1], note="ok"))
    g["soh_lag1"] = g.soh.shift(1)
    g["soh_mean_last5"] = g.soh.rolling(5, min_periods=1).mean()
    # slope of SOH over the last 10 cleaned cycles
    def slope(x):
        if len(x) < 3: return np.nan
        return np.polyfit(np.arange(len(x)), x, 1)[0]
    g["soh_slope_last10"] = g.soh.rolling(10, min_periods=3).apply(slope, raw=True)
    g["rul_cycles"] = eol - g.cycle_idx
    g["eol_cycle"] = eol
    rul_parts.append(g[g.cycle_idx <= eol])
rul = pd.concat(rul_parts, ignore_index=True)
rul = rul.dropna(subset=["soh_lag1", "soh_slope_last10"]).reset_index(drop=True)

# fill impedance gaps only at the very start of a cell (back-fill within cell)
for df_ in (soh, rul):
    for c in ["re", "rct", "imp_age_tests"]:
        df_[c] = df_.groupby("cell_id")[c].transform(lambda s: s.bfill())

rul["re_rct_sum"] = rul.re + rul.rct

soc.to_csv(os.path.join(OUT, "soc_dataset.csv"), index=False)
soh.to_csv(os.path.join(OUT, "soh_dataset.csv"), index=False)
rul.to_csv(os.path.join(OUT, "rul_dataset.csv"), index=False)
pd.DataFrame(log).to_csv(os.path.join(OUT, "cleaning_log.csv"), index=False)
pd.DataFrame(eol_info).to_csv(os.path.join(OUT, "eol_summary.csv"), index=False)
print("done", len(soc), len(soh), len(rul))
