# EV Battery Digital Twin

A digital twin of a Li-ion battery. Machine learning models trained on NASA
battery data estimate State of Charge (SOC), State of Health (SOH) and
Remaining Useful Life (RUL). A hardware rig measures a real 18650 cell and
sends live readings through AWS to a dashboard.

## Architecture

```
18650 cell -> INA260 + DS18B20 -> Arduino UNO R4 -> USB -> Python
    Python -> CSV file
    Python -> AWS IoT Core (MQTT/TLS) -> DynamoDB -> dashboard (localhost:8000)
    Python -> OPC UA server (optional)
```

## Results (NASA data, leave-one-cell-out)

Each cell is tested with models that never saw it during training.

| Estimate | Model | Mean absolute error | Cells |
|---|---|---|---|
| SOC | Gradient boosting | 2.06 percentage points | 7 |
| SOH | Gradient boosting | 2.6 percentage points | 7 |
| RUL | Gradient boosting, fed predicted SOH | 20.5 cycles | 6 |

Cells: B0005, B0006, B0007, B0018, B0033, B0034, B0036. B0036 never reaches
end of life (SOH 0.80), so it has no RUL result.

## Hardware rig

- Arduino UNO R4, INA260 (voltage and current), DS18B20 (temperature)
- 18650 cell with a switched resistive load
- One reading per second
- The discharge logger ends a test at 2.7 V or 50 °C and tells the user to
  switch off the load (the Arduino does not switch it)

On the rig, SOC comes from a generic voltage-to-SOC table plus measured
charge, and SOH comes from measured capacity, shown as a range.

## Repository layout

| Path | Contents |
|---|---|
| `rig/battery_logger.ino` | Discharge logger for the Arduino |
| `rig/rig_to_cloud.py` | Saves discharge readings to CSV and sends them to AWS |
| `rig/charge_to_cloud.py` | The same for charge readings |
| `rig/rig_twin_engine.py` | Physics-based SOC and SOH estimates |
| `rig/rig_dashboard.py`, `rig/rig_dashboard.html` | Live or replay dashboard |
| `rig/opcua_twin.py` | Optional OPC UA server |
| `rig/rig_ml_test.py` | Offline check of a saved test against the NASA models |
| `ml/build_datasets.py` | Cleans the NASA data into SOC, SOH and RUL datasets |
| `ml/step2finalpiepeline.py` | Trains and tests the SOH and RUL models |
| `ml/step4_finalsoc.py` | Trains the SOC model |
| `ml/step9_final_rul_extratrees.py` | Alternative RUL model (Extra Trees) |
| `ml/twin_demo.py`, `ml/step9_twin_demo_et.py` | SOH, SOC and RUL on one NASA cell |
| `ml/pipeline_results.csv` | SOH and RUL errors per held-out cell |
| `models/` | Trained SOC, SOH and RUL models |

## Setup

```bash
pip install numpy pandas scikit-learn joblib matplotlib pyserial awsiotsdk boto3 asyncua
```

Arduino libraries: Adafruit INA260, OneWire, DallasTemperature.

For AWS:
1. In `rig/rig_to_cloud.py` and `rig/charge_to_cloud.py`, set `ENDPOINT` to
   your AWS IoT endpoint and check `PORT`.
2. Put your device certificate, private key and Amazon Root CA 1 in
   `rig/certs/`.
3. Create an IoT rule that writes the topic `battery/telemetry` to the
   DynamoDB table `BatteryTelemetry` (region `ap-south-1`, partition key
   `device_id`, sort key `timestamp`).
4. Configure AWS credentials with read access to that table for the dashboard.

**Never commit certificates, keys or `.env` files.**

## Run

```bash
cd rig
python rig_to_cloud.py COM3                        # log and publish
python rig_dashboard.py                            # live dashboard
python rig_dashboard.py --csv FILE --speed 30      # replay a saved test
```

Training and demo scripts need the NASA PCoE battery dataset (CSV version),
which is not included. Build the datasets into `models/`:

```bash
python ml/build_datasets.py <cleaned_dataset_dir> models
```

`step4_finalsoc.py` expects `soc_dataset.csv.gz`, so compress
`models/soc_dataset.csv` before running it.

## Earlier simulation work

The scripts in the repository root are the first version of the project:
RandomForest SOH and RUL models, a 12S4P pack simulation, a physics-based
speed and range advisory, a simulated PID motor controller and a Streamlit
dashboard.

| File | What it does |
|---|---|
| `soh_rul_model.py`, `soh_rul_model_v2.py` | RandomForest SOH and RUL models |
| `baseline_comparison.py` | Comparison with a published SVR baseline |
| `speed_range_advisory.py` | Speed and range recommendation |
| `pid_motor_control.py`, `integrated_control_demo.py` | Simulated PID motor control |
| `pack_digital_twin.py` | 12S4P pack simulation |
| `mqtt_publisher.py`, `dashboard.py` | AWS publisher and Streamlit dashboard |

## Limitations

- The accuracy figures apply to NASA lab cells, not to the rig cell or an EV pack.
- The rig does not measure impedance, which the NASA SOH model needs. ML SOH
  values for the rig shown on the dashboard use assumed impedance and are
  illustrative only.
- The rig's physics-based SOC is approximate (about ±5 to 10 %).
- The saved models were trained on all seven cells, so demos on those cells
  look better than the figures above.
- The OPC UA server is anonymous and unsecured, for local demos only.
