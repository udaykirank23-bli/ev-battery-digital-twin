# EV Battery Digital Twin

A digital twin combining cell-level battery health prediction, pack-level
simulation, a physics-based driving advisory, and a closed-loop PID motor
speed controller — validated against real data and benchmarked against
published research.

## What it does

1. **Predicts battery State of Health (SOH) and Remaining Useful Life (RUL)**
   from voltage, temperature, and cycle count — trained on real NASA
   battery cycle data, validated via cross-battery generalization.
2. **Recommends a safe driving speed** using real vehicle physics
   (aerodynamic drag + rolling resistance), dynamically adjusted based on
   the battery's predicted health.
3. **Simulates a full 48-cell pack** (12S4P) from real cell-level
   trajectories, using correct series/parallel physics — pack capacity is
   bounded by its weakest series group, the real reason cell balancing
   matters in production BMS designs.
4. **Streams live telemetry** (simulated real-time replay) to AWS IoT
   Core over MQTT/TLS, stores it in DynamoDB, and displays it on a live
   Streamlit dashboard.
5. **Closes the loop with a tuned PID controller** — the speed advisory's
   recommendation becomes the PID's setpoint, which drives a simulated DC
   motor to actually reach and hold that speed, including disturbance
   rejection.

## Validated results
- **SOH prediction**: MAE 1.6 percentage points, R²=0.93
- **RUL prediction**: MAE improved 14.5% (27.5 → 23.5 cycles) via
  engineered degradation-rate features
- **Benchmarked against a published SVR baseline**: reproduced their
  exact methodology and found it performs worse than predicting the mean
  (R²=-4.86) on true future-cycle extrapolation, vs. R²=0.32 achieved here
  on the harder task of generalizing to an unseen battery
- **PID control**: 24× reduction in steady-state error (1.82 → 0.076
  rad/s) vs. proportional-only control, with validated disturbance
  rejection

## Files
| File | What it does |
|---|---|
| `soh_rul_model.py` | Baseline SOH/RUL RandomForest models |
| `soh_rul_model_v2.py` | Improved RUL model with degradation-rate features |
| `baseline_comparison.py` | Fair comparison against a published SVR baseline |
| `speed_range_advisory.py` | Physics-based speed/range recommendation |
| `pid_motor_control.py` | Standalone PID controller + simulated DC motor plant |
| `integrated_control_demo.py` | Connects the speed advisory's recommendation to the PID as its setpoint |
| `pack_digital_twin.py` | 12S4P pack-level simulation from real cell trajectories |
| `mqtt_publisher.py` | Streams simulated live telemetry to AWS IoT Core |
| `dashboard.py` | Streamlit dashboard reading live data from DynamoDB |

## Setup
1. Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib paho-mqtt python-dotenv streamlit boto3 plotly
```
2. For the MQTT publisher, create a `certs/` folder with your AWS IoT
   device certificate, private key, and Amazon Root CA 1, and a `.env`
   file with `AWS_IOT_ENDPOINT=your-endpoint-ats.iot.<region>.amazonaws.com`
   (see the cold-chain-monitor repo for the full AWS IoT Core setup
   process — same pattern).
3. For the dashboard, create a `.env` with an IAM user's
   `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` scoped to
   `AmazonDynamoDBReadOnlyAccess`.

**Never commit `certs/` or `.env` — both contain real credentials and
should be gitignored.**

## Known limitations
- Trained on lab-tested research cells (NASA dataset), not real EV pack
  cells
- No physical hardware — the PID controller runs entirely in simulation
- No SOC (State of Charge) estimation — the dataset used doesn't include
  raw current/time traces needed for Coulomb counting
- Speed advisory assumes constant speed (no traffic, elevation, or HVAC
  load modeled)
- Pack-level cell-imbalance simulation doesn't reproduce the *growing*
  divergence real packs show over their lifetime (a known, documented
  limitation — see project notes)
