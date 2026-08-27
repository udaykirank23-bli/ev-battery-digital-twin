"""
EV Battery Digital Twin -- Phase 2b: Improved RUL modeling
==============================================================
Adds rolling-window features that capture HOW FAST a battery is
degrading, not just its raw voltage/temperature/cycle position. This
targets the RUL model's original weakness: it leaned almost entirely on
cycle number rather than the electrical degradation signature.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

CSV_PATH = "battery_cycle_level_dataset_CLEAN_FINAL.csv"
CORE_BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
TEST_BATTERY = "B0018"
ROLLING_WINDOW = 5  # cycles


def load_and_filter(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["battery_id"].isin(CORE_BATTERIES)].copy()
    df = df.sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    return df


def add_degradation_rate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per battery, computes rolling-window features that capture the RATE
    of change, not just the instantaneous value -- this is what lets the
    model reason about degradation speed instead of just "how many
    cycles have happened so far."
    """
    df = df.copy()
    out_frames = []

    for battery_id, group in df.groupby("battery_id"):
        group = group.sort_values("cycle").copy()

        # Voltage drop rate: how much voltage has fallen over the last N cycles
        group["voltage_roll_mean"] = group["voltage"].rolling(ROLLING_WINDOW, min_periods=1).mean()
        group["voltage_slope"] = group["voltage"].diff(ROLLING_WINDOW) / ROLLING_WINDOW

        # Capacity fade rate over the last N cycles (the strongest physical signal)
        group["capacity_slope"] = group["capacity"].diff(ROLLING_WINDOW) / ROLLING_WINDOW
        group["capacity_roll_mean"] = group["capacity"].rolling(ROLLING_WINDOW, min_periods=1).mean()

        # Temperature volatility -- unstable temps can indicate developing faults
        group["temp_roll_std"] = group["temperature"].rolling(ROLLING_WINDOW, min_periods=1).std()

        out_frames.append(group)

    result = pd.concat(out_frames).sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    # First few rows per battery won't have a full rolling window -- fill with 0
    # (no prior degradation trend to report yet, which is a reasonable default)
    result = result.fillna(0)
    return result


def train_and_evaluate(df: pd.DataFrame, target: str, features: list):
    train_df = df[df["battery_id"] != TEST_BATTERY]
    test_df = df[df["battery_id"] == TEST_BATTERY]

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\n=== {target.upper()} prediction (held-out {TEST_BATTERY}) ===")
    print(f"MAE: {mae:.4f}")
    print(f"R^2: {r2:.4f}")

    importances = sorted(zip(features, model.feature_importances_), key=lambda x: -x[1])
    print("Feature importances (sorted):")
    for name, imp in importances:
        print(f"  {name}: {imp:.3f}")

    return model, mae, r2, y_test, preds


if __name__ == "__main__":
    df = load_and_filter(CSV_PATH)
    df = add_degradation_rate_features(df)

    OLD_FEATURES = ["voltage", "temperature", "cycle"]
    NEW_FEATURES = [
        "voltage", "temperature", "cycle",
        "voltage_slope", "capacity_slope",
        "voltage_roll_mean", "capacity_roll_mean", "temp_roll_std",
    ]

    print("### BASELINE (original 3 features) ###")
    _, old_mae, old_r2, _, _ = train_and_evaluate(df, "rul", OLD_FEATURES)

    print("\n### IMPROVED (with degradation-rate features) ###")
    _, new_mae, new_r2, y_test, preds = train_and_evaluate(df, "rul", NEW_FEATURES)

    print("\n=== Comparison ===")
    print(f"Baseline RUL MAE: {old_mae:.2f} cycles (R^2={old_r2:.3f})")
    print(f"Improved RUL MAE: {new_mae:.2f} cycles (R^2={new_r2:.3f})")
    improvement = 100 * (old_mae - new_mae) / old_mae
    print(f"Improvement: {improvement:.1f}%")

    # Plot comparison
    test_df = df[df["battery_id"] == TEST_BATTERY]
    plt.figure(figsize=(9, 5))
    plt.plot(test_df["cycle"].values, y_test.values, label="Actual RUL", marker="o", markersize=3)
    plt.plot(test_df["cycle"].values, preds, label="Predicted RUL (improved features)", marker="x", markersize=3)
    plt.xlabel("Cycle")
    plt.ylabel("RUL (cycles)")
    plt.title(f"Improved RUL Prediction vs Actual ({TEST_BATTERY}, held out)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("rul_predictions_improved.png", dpi=120)
    plt.close()
    print("\nSaved improved RUL prediction plot to rul_predictions_improved.png")
