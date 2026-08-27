"""
EV Battery Digital Twin -- Pack-Level Extension
===================================================
Combines many cell-level digital twins into a full pack, using a
standard series/parallel topology -- exactly how real EV packs are
built (e.g. Tesla's 21700 cells in large parallel groups arranged in
series "modules").

Key physics, matching how real packs actually behave:
  - PARALLEL cells: capacities roughly ADD (cells equalize voltage,
    current redistributes) -- a group of N parallel cells has combined
    capacity ~= sum of individual capacities.
  - SERIES groups: the whole string carries the SAME current over time,
    so total usable pack capacity is bounded by the WEAKEST series
    group -- this is the real, well-known reason cell balancing exists
    in production BMS designs. A pack is only as strong as its weakest
    series link.

Since we only have 4 real cell trajectories (B0005/6/7/18), we generate
a full pack's worth of cells by treating those 4 as templates and
applying realistic manufacturing-variance perturbations -- this is a
standard technique in pack-simulation research when individually-tested
cell data for an entire real pack isn't available (which is essentially
always, since testing hundreds of cells to failure is expensive).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = "battery_cycle_level_dataset_CLEAN_FINAL.csv"
TEMPLATE_BATTERIES = ["B0005", "B0006", "B0007", "B0018"]

# Pack topology -- 12S4P is a reasonable demo scale (real EV packs are
# often much larger, e.g. 96S or more, but this keeps computation and
# visualization manageable while demonstrating the exact same physics)
N_SERIES = 12
N_PARALLEL = 4
TOTAL_CELLS = N_SERIES * N_PARALLEL

# Manufacturing variance -- real cells from the same production batch
# still vary by a few percent in capacity and degradation rate
CAPACITY_VARIANCE_PCT = 0.04   # +/-4% initial capacity spread
DEGRADATION_VARIANCE_PCT = 0.06  # +/-6% degradation-rate spread

EOL_THRESHOLD_FRACTION = 0.70  # 70% of rated capacity, same convention as cell level

RANDOM_SEED = 42


def load_templates(csv_path: str) -> dict:
    """Loads each template battery's real capacity trajectory."""
    df = pd.read_csv(csv_path)
    templates = {}
    for battery_id in TEMPLATE_BATTERIES:
        group = df[df["battery_id"] == battery_id].sort_values("cycle")
        templates[battery_id] = group[["cycle", "capacity"]].reset_index(drop=True)
    return templates


def generate_pack_cells(templates: dict, total_cells: int, seed: int = RANDOM_SEED):
    """
    Generates `total_cells` synthetic cell trajectories by randomly
    assigning each cell a template and perturbing its capacity curve
    with realistic manufacturing variance.

    Returns a dict: cell_id -> DataFrame(cycle, capacity)
    """
    rng = np.random.default_rng(seed)
    template_ids = list(templates.keys())
    cells = {}

    # Use the shortest template's cycle range so every cell has data
    # for the full simulation window
    common_max_cycle = min(templates[t]["cycle"].max() for t in template_ids)

    for i in range(total_cells):
        cell_id = f"cell_{i:03d}"
        base_template_id = rng.choice(template_ids)
        base = templates[base_template_id]
        base = base[base["cycle"] <= common_max_cycle].copy()

        capacity_scale = 1 + rng.uniform(-CAPACITY_VARIANCE_PCT, CAPACITY_VARIANCE_PCT)
        degradation_scale = 1 + rng.uniform(-DEGRADATION_VARIANCE_PCT, DEGRADATION_VARIANCE_PCT)

        rated = base["capacity"].iloc[0]
        # Apply capacity scaling to the starting point, and degradation
        # scaling to how much capacity has been LOST from that start
        # (this way, "faster degrading" cells drift further from their
        # own start over time, not just start lower)
        loss_from_start = rated - base["capacity"]
        synthetic_capacity = (rated * capacity_scale) - (loss_from_start * degradation_scale)

        cells[cell_id] = pd.DataFrame({
            "cycle": base["cycle"].values,
            "capacity": synthetic_capacity.values,
            "template": base_template_id,
        })

    return cells, common_max_cycle


def compute_pack_metrics(cells: dict, n_series: int, n_parallel: int):
    """
    Arranges cells into a series/parallel topology and computes
    pack-level capacity, SOH, and cell-to-cell imbalance over cycles.
    """
    cell_ids = list(cells.keys())
    cycles = cells[cell_ids[0]]["cycle"].values

    # Assign cells to (series_position, parallel_slot)
    topology = {}
    idx = 0
    for s in range(n_series):
        for p in range(n_parallel):
            topology[(s, p)] = cell_ids[idx]
            idx += 1

    pack_capacity_per_cycle = []
    imbalance_std_per_cycle = []

    for cycle_idx in range(len(cycles)):
        # Capacity of each series group = sum of its parallel cells
        group_capacities = []
        all_cell_capacities_this_cycle = []

        for s in range(n_series):
            group_total = 0
            for p in range(n_parallel):
                cell_id = topology[(s, p)]
                cap = cells[cell_id]["capacity"].iloc[cycle_idx]
                group_total += cap
                all_cell_capacities_this_cycle.append(cap)
            group_capacities.append(group_total)

        # Pack is bounded by its WEAKEST series group (the real-world
        # cell-balancing constraint)
        pack_capacity = min(group_capacities)
        pack_capacity_per_cycle.append(pack_capacity)

        imbalance_std_per_cycle.append(np.std(all_cell_capacities_this_cycle))

    pack_df = pd.DataFrame({
        "cycle": cycles,
        "pack_capacity_ah_equiv": pack_capacity_per_cycle,
        "cell_imbalance_std": imbalance_std_per_cycle,
    })
    pack_df["pack_soh_pct"] = 100 * pack_df["pack_capacity_ah_equiv"] / pack_df["pack_capacity_ah_equiv"].iloc[0]

    return pack_df, topology


def compute_pack_rul(pack_df: pd.DataFrame, eol_fraction: float = EOL_THRESHOLD_FRACTION):
    """
    Finds the cycle at which the pack first crosses its EOL threshold,
    and computes RUL at every prior cycle.
    """
    eol_capacity = pack_df["pack_capacity_ah_equiv"].iloc[0] * eol_fraction
    below_eol = pack_df[pack_df["pack_capacity_ah_equiv"] <= eol_capacity]

    if below_eol.empty:
        pack_df["pack_rul_cycles"] = np.nan
        eol_cycle = None
    else:
        eol_cycle = below_eol["cycle"].iloc[0]
        pack_df["pack_rul_cycles"] = eol_cycle - pack_df["cycle"]
        pack_df.loc[pack_df["pack_rul_cycles"] < 0, "pack_rul_cycles"] = np.nan

    return pack_df, eol_cycle


def plot_pack_analysis(pack_df: pd.DataFrame, eol_cycle, out_path: str = "pack_analysis.png"):
    fig, axes = plt.subplots(2, 1, figsize=(9, 8))

    axes[0].plot(pack_df["cycle"], pack_df["pack_soh_pct"], color="darkblue", label="Pack SOH")
    axes[0].axhline(70, color="red", linestyle="--", alpha=0.6, label="EOL threshold (70%)")
    if eol_cycle:
        axes[0].axvline(eol_cycle, color="red", linestyle=":", alpha=0.6, label=f"Predicted pack EOL (cycle {eol_cycle})")
    axes[0].set_xlabel("Cycle")
    axes[0].set_ylabel("Pack SOH (%)")
    axes[0].set_title(f"Pack-Level SOH ({N_SERIES}S{N_PARALLEL}P, {TOTAL_CELLS} cells)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(pack_df["cycle"], pack_df["cell_imbalance_std"], color="darkorange")
    axes[1].set_xlabel("Cycle")
    axes[1].set_ylabel("Cell Capacity Std Dev (Ah)")
    axes[1].set_title("Cell-to-Cell Imbalance Over Time (early-warning signal)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved pack analysis plot to {out_path}")


if __name__ == "__main__":
    templates = load_templates(CSV_PATH)
    print(f"Loaded {len(templates)} template cells: {list(templates.keys())}")

    cells, common_max_cycle = generate_pack_cells(templates, TOTAL_CELLS)
    print(f"Generated {len(cells)} synthetic cells for a {N_SERIES}S{N_PARALLEL}P pack "
          f"(common cycle range: 1-{common_max_cycle})")

    pack_df, topology = compute_pack_metrics(cells, N_SERIES, N_PARALLEL)
    pack_df, eol_cycle = compute_pack_rul(pack_df)

    print("\n=== Pack-level summary ===")
    print(f"Starting pack SOH: {pack_df['pack_soh_pct'].iloc[0]:.1f}%")
    print(f"Final pack SOH (cycle {pack_df['cycle'].iloc[-1]}): {pack_df['pack_soh_pct'].iloc[-1]:.1f}%")
    print(f"Predicted pack EOL cycle: {eol_cycle if eol_cycle else 'not reached within data range'}")
    print(f"Starting cell imbalance (std): {pack_df['cell_imbalance_std'].iloc[0]:.4f} Ah")
    print(f"Final cell imbalance (std): {pack_df['cell_imbalance_std'].iloc[-1]:.4f} Ah")
    imbalance_growth = (pack_df['cell_imbalance_std'].iloc[-1] / pack_df['cell_imbalance_std'].iloc[0] - 1) * 100
    print(f"Imbalance growth over pack lifetime: {imbalance_growth:.1f}%")

    plot_pack_analysis(pack_df, eol_cycle)

    pack_df.to_csv("pack_level_results.csv", index=False)
    print("\nSaved full pack-level time series to pack_level_results.csv")
