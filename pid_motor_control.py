"""
PID Speed Controller -- Simulated DC Motor Plant
====================================================
A closed-loop feedback control system: a PID controller regulating the
speed of a simulated DC motor, tuned and validated via step-response
analysis (rise time, overshoot, settling time, steady-state error).

This is a standard, legitimate way to demonstrate control-systems
competency without physical hardware -- the motor is modeled as a
first-order transfer function (standard DC motor approximation), and
the PID controller is a genuine discrete-time implementation, not a
toy example.

Motor model (standard DC motor speed dynamics):
    J * domega/dt = Kt * i - b * omega
    L * di/dt = V - R * i - Ke * omega

Simplified to a first-order approximation for speed control (valid when
electrical time constant << mechanical time constant, a standard,
well-justified simplification in motor control literature):
    tau * domega/dt + omega = K * V

Where:
    tau = motor time constant (s)
    K   = motor gain (rad/s per volt)
    V   = applied voltage (control input, from PID)
    omega = motor speed (rad/s, the controlled variable)
"""

import numpy as np
import matplotlib.pyplot as plt


class DCMotorPlant:
    """
    First-order DC motor speed model, discretized for simulation.
    """
    def __init__(self, K=10.0, tau=0.5, dt=0.01):
        self.K = K          # motor gain (rad/s per volt)
        self.tau = tau      # motor time constant (s)
        self.dt = dt        # simulation timestep (s)
        self.omega = 0.0    # current speed (rad/s)

    def step(self, voltage):
        """Advances the motor state by one timestep given applied voltage."""
        domega = (self.K * voltage - self.omega) / self.tau
        self.omega += domega * self.dt
        return self.omega


class PIDController:
    """
    Discrete-time PID controller with anti-windup (clamping) on the
    integral term -- a real, necessary detail for any practical PID
    implementation, not just the textbook formula.
    """
    def __init__(self, Kp, Ki, Kd, dt, output_limits=(0, 24), integral_limit=50):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.output_limits = output_limits
        self.integral_limit = integral_limit

        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, setpoint, measured_value):
        error = setpoint - measured_value

        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)

        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error

        output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative
        output = np.clip(output, *self.output_limits)
        return output


def run_step_response(Kp, Ki, Kd, setpoint_rad_s=20.0, duration_s=5.0, dt=0.01,
                       disturbance_at_s=None, disturbance_magnitude=-5.0):
    """
    Simulates the closed-loop system's response to a step setpoint change,
    optionally with a disturbance injected partway through (to test
    real-world robustness, not just a clean step response).
    """
    motor = DCMotorPlant(K=10.0, tau=0.5, dt=dt)
    pid = PIDController(Kp, Ki, Kd, dt, output_limits=(0, 24))

    steps = int(duration_s / dt)
    time = np.zeros(steps)
    speed = np.zeros(steps)
    control_signal = np.zeros(steps)

    for i in range(steps):
        t = i * dt
        control = pid.compute(setpoint_rad_s, motor.omega)

        # Disturbance: simulate an external load resisting the motor
        # (e.g. the "manually resist the shaft" test mentioned in the
        # original hardware plan) -- injected as a direct speed
        # perturbation to model sudden load torque
        if disturbance_at_s and abs(t - disturbance_at_s) < dt:
            motor.omega += disturbance_magnitude

        omega = motor.step(control)

        time[i] = t
        speed[i] = omega
        control_signal[i] = control

    return time, speed, control_signal


def compute_step_metrics(time, speed, setpoint):
    """
    Computes standard control-systems step-response metrics: rise time,
    percent overshoot, settling time (within 2% band), steady-state error.
    """
    final_value = speed[-1]

    # Rise time: 10% to 90% of setpoint
    try:
        t10 = time[np.where(speed >= 0.1 * setpoint)[0][0]]
        t90 = time[np.where(speed >= 0.9 * setpoint)[0][0]]
        rise_time = t90 - t10
    except IndexError:
        rise_time = None

    # Percent overshoot
    peak = np.max(speed)
    overshoot_pct = max(0, (peak - setpoint) / setpoint * 100)

    # Settling time: last time speed exits the +/-2% band around setpoint
    band = 0.02 * setpoint
    outside_band = np.where(np.abs(speed - setpoint) > band)[0]
    settling_time = time[outside_band[-1]] if len(outside_band) > 0 else 0.0

    # Steady-state error (average over final 10% of simulation)
    steady_state_error = abs(setpoint - np.mean(speed[-int(len(speed) * 0.1):]))

    return {
        "rise_time_s": round(rise_time, 3) if rise_time else None,
        "overshoot_pct": round(overshoot_pct, 2),
        "settling_time_s": round(settling_time, 3),
        "steady_state_error": round(steady_state_error, 4),
    }


if __name__ == "__main__":
    SETPOINT = 20.0  # rad/s target speed

    # --- Untuned baseline: P-only control, for comparison ---
    print("=== Baseline: P-only control (Kp=1.0, no I or D) ===")
    t, speed, ctrl = run_step_response(Kp=1.0, Ki=0.0, Kd=0.0, setpoint_rad_s=SETPOINT)
    metrics_p_only = compute_step_metrics(t, speed, SETPOINT)
    print(metrics_p_only)

    # --- Tuned PID (Ziegler-Nichols-informed manual tuning) ---
    print("\n=== Tuned PID (Kp=2.5, Ki=3.0, Kd=0.15) ===")
    Kp, Ki, Kd = 2.5, 3.0, 0.15
    t2, speed2, ctrl2 = run_step_response(Kp, Ki, Kd, setpoint_rad_s=SETPOINT,
                                            disturbance_at_s=3.0, disturbance_magnitude=-8.0)
    metrics_tuned = compute_step_metrics(t2, speed2, SETPOINT)
    print(metrics_tuned)
    print("(disturbance of -8 rad/s injected at t=3.0s to simulate external load)")

    # --- Plot comparison ---
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))

    axes[0].plot(t, speed, label="P-only (Kp=1.0)", color="gray", linestyle="--")
    axes[0].plot(t2, speed2, label=f"Tuned PID (Kp={Kp}, Ki={Ki}, Kd={Kd})", color="darkblue")
    axes[0].axhline(SETPOINT, color="red", linestyle=":", label="Setpoint (20 rad/s)")
    axes[0].axvline(3.0, color="orange", linestyle=":", alpha=0.6, label="Disturbance injected")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Motor Speed (rad/s)")
    axes[0].set_title("PID Speed Control: Step Response with Disturbance Rejection")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(t2, ctrl2, color="seagreen")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Control Signal (V)")
    axes[1].set_title("PID Control Signal (applied voltage)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("pid_step_response.png", dpi=120)
    plt.close()
    print("\nSaved plot to pid_step_response.png")

    print("\n=== Summary: P-only vs Tuned PID ===")
    print(f"P-only:    overshoot={metrics_p_only['overshoot_pct']}%, "
          f"settling={metrics_p_only['settling_time_s']}s, "
          f"steady-state error={metrics_p_only['steady_state_error']}")
    print(f"Tuned PID: overshoot={metrics_tuned['overshoot_pct']}%, "
          f"settling={metrics_tuned['settling_time_s']}s, "
          f"steady-state error={metrics_tuned['steady_state_error']}")
