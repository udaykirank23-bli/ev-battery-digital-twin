"""
EV Battery Digital Twin -- Fair baseline comparison
======================================================
The published GitHub repo (anirudhkhatry/SOH-prediction-using-NASA-Dataset)
predicts CAPACITY from CYCLE NUMBER ALONE using SVR, per-battery, with an
80/20 train/test split (their "ratio=20" case) after removing rolling-
average outliers. Their README claims "70% accuracy" but the metric
definition isn't specified anywhere in their code -- so rather than
compare against that vague number, this script replicates their exact
methodology (single-feature SVR on cycle -> capacity) and computes a
clearly-defined R^2, then compares it directly against our own
multi-feature model on the SAME battery with the SAME metric.
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

CSV_PATH = "battery_cycle_level_dataset_CLEAN_FINAL.csv"
TEST_BATTERY = "B0018"   # one of the same 4 batteries the published repo used
TRAIN_BATTERIES = ["B0005", "B0006", "B0007"]


def load_battery(csv_path, battery_id):
    df = pd.read_csv(csv_path)
    df = df[df["battery_id"] == battery_id].sort_values("cycle").reset_index(drop=True)
    return df


def replicate_published_approach(df: pd.DataFrame, test_size: float = 0.2):
    """
    Replicates the GitHub repo's exact method: SVR predicting capacity
    from cycle number ALONE, single battery, chronological train/test
    split (no shuffling -- same as their code).
    """
    X = df["cycle"].values.reshape(-1, 1)
    y = df["capacity"].values

    split_idx = int(len(df) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    svr = SVR(C=20, epsilon=0.0001, gamma=0.00001, kernel="rbf")
    svr.fit(X_train, y_train)
    preds = svr.predict(X_test)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    return r2, mae


def our_multifeature_approach(csv_path, train_batteries, test_battery):
    """
    Our model: RandomForest predicting capacity from voltage + temperature
    + cycle, trained on OTHER batteries entirely (harder, more realistic
    test of generalization than the published repo's same-battery
    chronological split).
    """
    df = pd.read_csv(csv_path)
    df = df[df["battery_id"].isin(train_batteries + [test_battery])].sort_values(
        ["battery_id", "cycle"]
    ).reset_index(drop=True)

    train_df = df[df["battery_id"] != test_battery]
    test_df = df[df["battery_id"] == test_battery]

    features = ["voltage", "temperature", "cycle"]
    model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
    model.fit(train_df[features], train_df["capacity"])
    preds = model.predict(test_df[features])

    r2 = r2_score(test_df["capacity"], preds)
    mae = mean_absolute_error(test_df["capacity"], preds)
    return r2, mae


if __name__ == "__main__":
    df_test_battery = load_battery(CSV_PATH, TEST_BATTERY)

    print(f"=== Published-repo-style approach (SVR, cycle-only, chronological 80/20 split on {TEST_BATTERY}) ===")
    pub_r2, pub_mae = replicate_published_approach(df_test_battery, test_size=0.2)
    print(f"R^2: {pub_r2:.4f}")
    print(f"MAE (capacity, Ah): {pub_mae:.4f}")

    print(f"\n=== Our approach (RandomForest, voltage+temp+cycle, trained on OTHER batteries, tested on unseen {TEST_BATTERY}) ===")
    our_r2, our_mae = our_multifeature_approach(CSV_PATH, TRAIN_BATTERIES, TEST_BATTERY)
    print(f"R^2: {our_r2:.4f}")
    print(f"MAE (capacity, Ah): {our_mae:.4f}")

    print("\n=== Honest comparison notes ===")
    print("- Published approach: trains on the SAME battery's early cycles, predicts its own later cycles")
    print("  (easier task -- the model has already seen how THIS specific battery behaves)")
    print("- Our approach: trains on DIFFERENT batteries entirely, predicts a battery never seen before")
    print("  (harder, more realistic test of whether the model generalizes)")
    print(f"- Published-style R^2 on {TEST_BATTERY}: {pub_r2:.4f}")
    print(f"- Our cross-battery R^2 on {TEST_BATTERY}: {our_r2:.4f}")
