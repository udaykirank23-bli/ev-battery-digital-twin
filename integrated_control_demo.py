"""
EV Battery Digital Twin -- Integrated Control Loop
=====================================================
Connects the two previously-standalone modules into one real pipeline:

  Battery SOH  -->  Speed/Range Advisory  -->  PID Setpoint  -->  Motor Control

Instead of the PID controller holding an arbitrary, hand-picked speed,
it now holds whatever speed the battery-aware advisory module actually
recommends -- so a degraded battery doesn't just get a "slower speed
number" printed to a log, it actually drives the motor slower in
closed-loop simulation.

Physics link: vehicle speed (km/h, from the advisory module) is
converted to wheel angular velocity (rad/s, what the PID/motor model
operates on) via a standard wheel-radius relationship: v = omega * r.
"""

import numpy as np
import matplotlib.pyplot as plt

from speed_range_advisory import recommend_speed_for_target, BATTERY_CAPACITY_WH
from pid_motor_control import DCMotorPlant, PIDController, compute_step_metrics

WHEEL_RADIUS_M = 0.30  # typical compact EV wheel radius


def kmh_to_wheel_rad_s(speed_kmh: float) -> float:
    """Converts vehicle speed (km/h) to wheel angular velocity (rad/s)."""
    v_ms = speed_kmh / 3.6
    return v_ms / WHEEL_RADIUS_M


def run_integrated_scenario(current_soc_pct, target_soc_pct, target_time_h, soh_pct, label):
    """
    Full pipeline for one scenario: get the battery-aware speed
    recommendation, convert it to a motor setpoint, and run the PID
    closed-loop simulation to actually reach and hold that speed.
    """
    advisory = recommend_speed_for_target(
        current_soc_pct=current_soc_pct,
        target_soc_pct=target_soc_pct,
        target_time_h=target_time_h,
        battery_capacity_wh=BATTERY_CAPACITY_WH,
        soh_pct=soh_pct,
    )

    if not advisory["feasible"]:
        print(f"[{label}] Target infeasible: {advisory['reason']}")
        return None

    setpoint_kmh = advisory["recommended_speed_kmh"]
    setpoint_rad_s = kmh_to_wheel_rad_s(setpoint_kmh)

    print(f"\n=== {label} (SOH={soh_pct}%) ===")
    print(f"Speed advisory recommends: {setpoint_kmh} km/h "
          f"(final SOC would be {advisory['final_soc_pct']}%)")
    print(f"Converted to motor setpoint: {setpoint_rad_s:.2f} rad/s")

    motor = DCMotorPlant(K=10.0, tau=0.5, dt=0.01)
    pid = PIDController(Kp=2.5, Ki=3.0, Kd=0.15, dt=0.01, output_limits=(0, 24))

    duration_s = 5.0
    steps = int(duration_s / 0.01)
    time = np.zeros(steps)
    speed = np.zeros(steps)

    for i in range(steps):
        control = pid.compute(setpoint_rad_s, motor.omega)
        omega = motor.step(control)
        time[i] = i * 0.01
        speed[i] = omega

    metrics = compute_step_metrics(time, speed, setpoint_rad_s)
    print(f"Step response: {metrics}")

    return {
        "label": label,
        "setpoint_kmh": setpoint_kmh,
        "setpoint_rad_s": setpoint_rad_s,
        "time": time,
        "speed": speed,
        "metrics": metrics,
    }


if __name__ == "__main__":
    # Same two scenarios as the original standalone modules, now run
    # through the full connected pipeline
    healthy = run_integrated_scenario(
        current_soc_pct=70, target_soc_pct=20, target_time_h=2.0,
        soh_pct=100.0, label="Healthy battery"
    )
    degraded = run_integrated_scenario(
        current_soc_pct=70, target_soc_pct=20, target_time_h=2.0,
        soh_pct=84.7, label="Degraded battery"
    )

    # --- Plot both closed-loop responses together ---
    plt.figure(figsize=(9, 5))
    for result, color in [(healthy, "seagreen"), (degraded, "darkorange")]:
        plt.plot(result["time"], result["speed"],
                  label=f"{result['label']}: setpoint={result['setpoint_kmh']} km/h "
                        f"({result['setpoint_rad_s']:.1f} rad/s)",
                  color=color)
        plt.axhline(result["setpoint_rad_s"], color=color, linestyle=":", alpha=0.4)

    plt.xlabel("Time (s)")
    plt.ylabel("Wheel Angular Speed (rad/s)")
    plt.title("Integrated Pipeline: Battery SOH -> Speed Advisory -> PID Setpoint -> Motor Control")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("integrated_control_response.png", dpi=120)
    plt.close()

    print("\n=== Confirmation the pipeline is genuinely connected ===")
    print(f"Healthy battery drove the motor to:  {healthy['setpoint_rad_s']:.2f} rad/s "
          f"({healthy['setpoint_kmh']} km/h)")
    print(f"Degraded battery drove the motor to: {degraded['setpoint_rad_s']:.2f} rad/s "
          f"({degraded['setpoint_kmh']} km/h)")
    print("The PID setpoint is no longer hand-picked -- it comes directly from the "
          "battery-aware speed advisory module.")
    print("\nSaved plot to integrated_control_response.png")
