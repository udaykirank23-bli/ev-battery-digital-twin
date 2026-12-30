"""Step 9: train and save the FINAL RUL model (Extra Trees) on all cells that reach end of life.

Same features as before (relative features, no cycle number). Saved separately so the earlier
gradient-boosting model (final_rul_model.joblib) is kept.

Run:  python step9_final_rul_extratrees.py [folder-with-datasets]
Needs: pandas numpy scikit-learn joblib
Output (in the datasets folder): final_rul_model_et.joblib
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "models"))
N_BASE = 5

rul = pd.read_csv(DATA / "rul_dataset.csv").sort_values(["cell_id", "cycle_idx"]).reset_index(drop=True)
base = [c for c in rul.columns if c not in ("cell_id", "rul_cycles", "eol_cycle", "capacity_ah")]
rel_cols = [c for c in base if c.startswith(("dis_", "chg_"))] + ["re", "rct"]
for c in rel_cols:
    ref = rul.groupby("cell_id")[c].transform(lambda s: s.iloc[:N_BASE].median())
    rul[c + "_rel"] = rul[c] / ref.replace(0, np.nan)
FEATS = [c for c in base if c not in rel_cols and c != "cycle_idx"] + [c + "_rel" for c in rel_cols]

model = make_pipeline(SimpleImputer(strategy="median"),
                      ExtraTreesRegressor(300, min_samples_leaf=5, random_state=42, n_jobs=-1))
model.fit(rul[FEATS], rul["rul_cycles"])

p = np.clip(model.predict(rul[FEATS]), 0, None)
chk = rul.assign(abs_err=np.abs(p - rul.rul_cycles)).groupby("cell_id").abs_err.mean().round(2)
print("In-sample RUL MAE per cell (optimistic, trained on these cells):")
print(chk.to_string())

joblib.dump({"model": model, "features": FEATS, "rel_cols": rel_cols, "n_base": N_BASE},
            DATA / "final_rul_model_et.joblib")
print("\nSaved final_rul_model_et.joblib")
