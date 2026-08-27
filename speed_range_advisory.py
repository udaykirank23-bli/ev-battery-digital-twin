"""
EV Battery Digital Twin -- Speed/Range Advisory
==================================================
Physics-based vehicle energy consumption model (aerodynamic drag +
rolling resistance) combined with battery state to:
  1. Estimate energy consumption rate (Wh/km) at a given speed
  2. Estimate remaining range/time at a given speed
  3. Recommend a speed band to hit a target SOC by a target time/distance

Standard EV physics -- these are the same force equations used in real
vehicle energy modeling (e.g. what's behind range estimators in
production EVs).
"""

import numpy as np

# ---------------------------------------------------------------------
# Vehicle parameters -- tune these to represent a specific EV, or leave
# as reasonable defaults for a compact EV (e.g. similar to a Tata Nexon
# EV / MG Comet class vehicle)
# ---------------------------------------------------------------------
VEHICLE_MASS_KG = 1400          # curb weight + typical payload
DRAG_COEFFICIENT = 0.29         # Cd -- typical for a compact EV
FRONTAL_AREA_M2 = 2.3           # A
ROLLING_RESISTANCE_COEFF = 0.01 # Crr -- typical for road tires on tarmac
AIR_DENSITY_KG_M3 = 1.225       # rho, sea level
GRAVITY = 9.81
DRIVETRAIN_EFFICIENCY = 0.85    # accounts for motor + inverter + transmission losses

BATTERY_CAPACITY_WH = 30000     # 30 kWh pack -- adjust to your reference vehicle


def power_required_w(speed_kmh: float) -> float:
    """
    Total mechanical power (Watts) needed to maintain constant speed,
    combining aerodynamic drag and rolling resistance. Ignores
    acceleration, hill-climbing, and accessory loads (AC, etc.) for
    this baseline version.
    """
    v_ms = speed_kmh / 3.6

    drag_force_n = 0.5 * AIR_DENSITY_KG_M3 * DRAG_COEFFICIENT * FRONTAL_AREA_M2 * v_ms ** 2
    rolling_force_n = ROLLING_RESISTANCE_COEFF * VEHICLE_MASS_KG * GRAVITY

    total_force_n = drag_force_n + rolling_force_n
    mechanical_power_w = total_force_n * v_ms

    # Account for drivetrain losses -- battery has to supply more than
    # what reaches the wheels
    electrical_power_w = mechanical_power_w / DRIVETRAIN_EFFICIENCY
    return electrical_power_w


def energy_consumption_wh_per_km(speed_kmh: float) -> float:
    """
    Energy consumed per km traveled, at a constant speed.
    """
    if speed_kmh <= 0:
        return np.inf
    power_w = power_required_w(speed_kmh)
    time_h = 1.0 / speed_kmh  # hours to travel 1 km at this speed
    energy_wh = power_w * time_h
    return energy_wh


def estimate_range_km(available_energy_wh: float, speed_kmh: float) -> float:
    """
    Range achievable at a constant speed, given available usable energy.
    """
    rate = energy_consumption_wh_per_km(speed_kmh)
    if rate <= 0:
        return np.inf
    return available_energy_wh / rate


def soc_after_driving(current_soc_pct: float, battery_capacity_wh: float,
                       speed_kmh: float, duration_h: float) -> float:
    """
    Predicts SOC (%) after driving at a constant speed for a given
    duration.
    """
    power_w = power_required_w(speed_kmh)
    energy_used_wh = power_w * duration_h
    current_energy_wh = (current_soc_pct / 100) * battery_capacity_wh
    remaining_energy_wh = max(current_energy_wh - energy_used_wh, 0)
    return 100 * remaining_energy_wh / battery_capacity_wh


def recommend_speed_for_target(
    current_soc_pct: float,
    target_soc_pct: float,
    target_time_h: float,
    battery_capacity_wh: float = BATTERY_CAPACITY_WH,
    speed_range_kmh: tuple = (20, 120),
) -> dict:
    """
    Given a target ("I need at least target_soc_pct% charge left after
    target_time_h hours of driving"), finds the fastest constant speed
    that still satisfies the target -- i.e. the maximum speed you can
    drive while ending at or above the target SOC.

    Returns a dict with the recommended speed and the resulting SOC/range.
    """
    energy_budget_wh = ((current_soc_pct - target_soc_pct) / 100) * battery_capacity_wh

    if energy_budget_wh <= 0:
        return {
            "feasible": False,
            "reason": "Target SOC is not lower than current SOC -- no driving budget available.",
        }

    # Search speeds from fastest to slowest, find the fastest one that
    # doesn't exceed the energy budget over the target time
    candidate_speeds = np.arange(speed_range_kmh[1], speed_range_kmh[0] - 1, -1)
    best_speed = None

    for speed in candidate_speeds:
        power_w = power_required_w(speed)
        energy_used_wh = power_w * target_time_h
        if energy_used_wh <= energy_budget_wh:
            best_speed = speed
            break

    if best_speed is None:
        return {
            "feasible": False,
            "reason": f"Even the slowest speed ({speed_range_kmh[0]} km/h) exceeds the energy budget "
                      f"for {target_time_h}h -- target is not achievable.",
        }

    distance_km = best_speed * target_time_h
    final_soc = soc_after_driving(current_soc_pct, battery_capacity_wh, best_speed, target_time_h)

    return {
        "feasible": True,
        "recommended_speed_kmh": int(best_speed),
        "distance_covered_km": round(distance_km, 1),
        "final_soc_pct": round(final_soc, 1),
        "energy_consumption_wh_per_km": round(energy_consumption_wh_per_km(best_speed), 1),
    }


if __name__ == "__main__":
    print("=== Energy consumption at different speeds ===")
    for speed in [40, 60, 80, 100, 120]:
        rate = energy_consumption_wh_per_km(speed)
        rng = estimate_range_km(BATTERY_CAPACITY_WH * 0.8, speed)  # from 80% SOC
        print(f"{speed} km/h: {rate:.1f} Wh/km, range from 80% SOC: {rng:.0f} km")

    print("\n=== Speed recommendation example ===")
    print("Scenario: currently at 70% SOC, need at least 20% remaining after 2 hours of driving")
    result = recommend_speed_for_target(
        current_soc_pct=70,
        target_soc_pct=20,
        target_time_h=2.0,
    )
    print(result)

    print("\n=== Infeasible scenario example ===")
    print("Scenario: currently at 30% SOC, need at least 25% remaining after 3 hours (very tight budget)")
    result2 = recommend_speed_for_target(
        current_soc_pct=30,
        target_soc_pct=25,
        target_time_h=3.0,
    )
    print(result2)
