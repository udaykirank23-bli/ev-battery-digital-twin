"""
EV Battery Digital Twin -- Phase 2: SOH & RUL modeling
=========================================================
Uses the real NASA battery cycle-level dataset (battery_id, cycle,
voltage, temperature, capacity, soh, rul columns already provided).

Since SOH/RUL are given as ground truth here, the task is reframed as:
predict SOH and RUL from voltage + temperature + cycle number alone --
this mirrors the real-world problem (you don't get a magic "SOH sensor"
in an actual EV, you infer it from raw measurements).

Run this after adjusting CSV_PATH to point at your file.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CSV_PATH = "battery_cycle_level_dataset_CLEAN_FINAL.csv"

# Batteries with enough cycles to be useful for degradation modeling
# (many others in the dataset only have 1 cycle recorded -- not useful here)
CORE_BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

# Held-out battery for testing -- the model never sees this battery's
# data during training, which tests real generalization
TEST_BATTERY = "B0018"


def load_and_filter(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["battery_id"].isin(CORE_BATTERIES)].copy()
    df = df.sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    return df


def plot_degradation_curves(df: pd.DataFrame, out_path: str = "soh_degradation.png"):
    plt.figure(figsize=(9, 5))
    for battery_id, group in df.groupby("battery_id"):
        plt.plot(group["cycle"], group["soh"] * 100, label=battery_id)
    plt.axhline(70, color="red", linestyle="--", alpha=0.5, label="EOL threshold (70%)")
    plt.xlabel("Cycle")
    plt.ylabel("SOH (%)")
    plt.title("Battery SOH Degradation Over Cycles")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved degradation plot to {out_path}")


def train_and_evaluate(df: pd.DataFrame, target: str):
    train_df = df[df["battery_id"] != TEST_BATTERY]
    test_df = df[df["battery_id"] == TEST_BATTERY]

    features = ["voltage", "temperature", "cycle"]
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\n=== {target.upper()} prediction (tested on held-out {TEST_BATTERY}) ===")
    print(f"MAE: {mae:.4f}")
    print(f"R^2: {r2:.4f}")

    importances = dict(zip(features, model.feature_importances_))
    print("Feature importances:", {k: round(v, 3) for k, v in importances.items()})

    return model, mae, r2, X_test, y_test, preds


def plot_predictions(test_df, y_true, y_pred, target, out_path):
    plt.figure(figsize=(9, 5))
    plt.plot(test_df["cycle"].values, y_true.values, label=f"Actual {target}", marker="o", markersize=3)
    plt.plot(test_df["cycle"].values, y_pred, label=f"Predicted {target}", marker="x", markersize=3)
    plt.xlabel("Cycle")
    plt.ylabel(target.upper())
    plt.title(f"{target.upper()}: Actual vs Predicted ({TEST_BATTERY}, held out)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved {target} prediction plot to {out_path}")


if __name__ == "__main__":
    df = load_and_filter(CSV_PATH)
    print(f"Loaded {len(df)} rows across {df['battery_id'].nunique()} batteries: {df['battery_id'].unique().tolist()}")

    plot_degradation_curves(df)

    # SOH model
    soh_model, soh_mae, soh_r2, X_test, y_soh_test, soh_preds = train_and_evaluate(df, "soh")
    test_df = df[df["battery_id"] == TEST_BATTERY]
    plot_predictions(test_df, y_soh_test, soh_preds, "soh", "soh_predictions.png")

    # RUL model
    rul_model, rul_mae, rul_r2, X_test2, y_rul_test, rul_preds = train_and_evaluate(df, "rul")
    plot_predictions(test_df, y_rul_test, rul_preds, "rul", "rul_predictions.png")

    print("\n=== Summary ===")
    print(f"SOH prediction: MAE={soh_mae:.4f} (i.e. avg error of {soh_mae*100:.1f} percentage points), R^2={soh_r2:.3f}")
    print(f"RUL prediction: MAE={rul_mae:.2f} cycles, R^2={rul_r2:.3f}")
