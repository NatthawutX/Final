"""
plot_comparison.py
==================
Run PPO model & Fixed-time baseline for each traffic scenario,
collect metrics, and produce comparison bar charts.

Usage:
    python plot_comparison.py                 # headless (fast)
    python plot_comparison.py --gui           # watch in SUMO GUI
    python plot_comparison.py --skip-sim      # only plot from cached CSV
"""

import os, sys, argparse, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if 'SUMO_HOME' in os.environ:
    sys.path.insert(0, os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import sumolib

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------
NET_FILE      = "map.net.xml"
SCENARIOS     = {
    "Morning": "routes_morning.rou.xml",
    "Midday":  "routes_midday.rou.xml",
    "Evening": "routes_evening.rou.xml",
}
SIM_DURATION  = 3600          # seconds (1 hour)
METRIC_INTERVAL = 60          # collect snapshot every 60 s
MODEL_PATH    = "models_sb3/PPO/best_model.zip"
CSV_OUTPUT    = "comparison_metrics.csv"

# Target intersections for the research paper (summary table)
TARGET_TLS = ["257288852", "269822794"]

# ---------------------------------------------------------------------------
# Helper: start a SUMO instance
# ---------------------------------------------------------------------------
def start_sumo(route_file, gui=False, teleport=-1):
    """Start SUMO and return list of TLS ids + lane mappings."""
    binary = sumolib.checkBinary('sumo-gui') if gui else sumolib.checkBinary('sumo')
    cmd = [
        binary, "-n", NET_FILE, "-r", route_file,
        "--no-step-log", "true", "-W", "true",
        "--ignore-route-errors", "true",
        f"--time-to-teleport", str(teleport),
    ]
    traci.start(cmd)

    tls_ids = list(traci.trafficlight.getIDList())

    tls_lanes = {}
    for tls_id in tls_ids:
        incoming, outgoing = set(), set()
        try:
            for link in traci.trafficlight.getControlledLinks(tls_id):
                if link:
                    incoming.add(link[0][0])
                    outgoing.add(link[0][1])
        except Exception:
            pass
        tls_lanes[tls_id] = {"in": incoming, "out": outgoing}

    return tls_ids, tls_lanes


# ---------------------------------------------------------------------------
# Collect time-series metrics from a running simulation
# ---------------------------------------------------------------------------
def collect_metrics(tls_ids, tls_lanes, label, scenario_name):
    """Step through the already-started SUMO and return a list of dicts."""
    passed = {tid: set() for tid in tls_ids}
    rows = []

    for step in range(1, SIM_DURATION + 1):
        traci.simulationStep()

        # Track vehicles that passed each intersection
        for tid in tls_ids:
            for lane in tls_lanes[tid]["out"]:
                try:
                    for vid in traci.lane.getLastStepVehicleIDs(lane):
                        passed[tid].add(vid)
                except traci.exceptions.TraCIException:
                    pass

        if step % METRIC_INTERVAL == 0:
            for tid in tls_ids:
                total_wait = 0.0
                total_queue = 0
                for lane in tls_lanes[tid]["in"]:
                    try:
                        total_wait  += traci.lane.getWaitingTime(lane)
                        total_queue += traci.lane.getLastStepHaltingNumber(lane)
                    except traci.exceptions.TraCIException:
                        pass
                rows.append({
                    "controller":     label,
                    "scenario":       scenario_name,
                    "step":           step,
                    "tls_id":         tid,
                    "waiting_time":   total_wait,
                    "queue_length":   total_queue,
                    "throughput":     len(passed[tid]),
                })
    return rows


# ---------------------------------------------------------------------------
# Run Fixed-time baseline for ONE scenario
# ---------------------------------------------------------------------------
def run_baseline(scenario_name, route_file, gui=False):
    """Run fixed-time (30 s green / 3 s yellow) and collect metrics."""
    tls_ids, tls_lanes = start_sumo(route_file, gui=gui, teleport=-1)

    # Override all TLS programs to 30 s green / 3 s yellow
    for tid in tls_ids:
        logics = traci.trafficlight.getAllProgramLogics(tid)
        if not logics:
            continue
        logic = logics[0]
        new_phases = []
        for phase in logic.phases:
            if 'G' in phase.state or 'g' in phase.state:
                new_phases.append(traci.trafficlight.Phase(30, phase.state))
            elif 'y' in phase.state or 'Y' in phase.state:
                new_phases.append(traci.trafficlight.Phase(3, phase.state))
            else:
                new_phases.append(traci.trafficlight.Phase(phase.duration, phase.state))
        new_logic = traci.trafficlight.Logic(logic.programID, logic.type,
                                              logic.currentPhaseIndex, new_phases)
        traci.trafficlight.setProgramLogic(tid, new_logic)

    rows = collect_metrics(tls_ids, tls_lanes, "Fixed-time", scenario_name)
    traci.close()
    return rows


# ---------------------------------------------------------------------------
# Run PPO model for ONE scenario
# ---------------------------------------------------------------------------
def run_ppo(scenario_name, route_file, gui=False):
    """Load the trained PPO model and evaluate on a single scenario."""
    from stable_baselines3 import PPO
    import supersuit as ss
    from sumo_env import env_creator

    env_config = {
        "net_file":      NET_FILE,
        "route_file":    route_file,       # single file
        "use_gui":       gui,
        "sim_max_time":  SIM_DURATION,
    }

    env = env_creator(env_config)
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1,
                                 base_class='stable_baselines3')

    model = PPO.load(MODEL_PATH, env=env)

    obs = env.reset()

    # We still need to collect metrics through TraCI while the agent runs.
    # The agent env already has a traci connection, so we extract it indirectly.
    # Instead, we'll run the agent AND collect metrics through the same traci call.
    # Problem: SuperSuit wraps the env, so direct traci access needs to go through
    # the underlying env.  We collect metrics AFTER each agent step.

    # Unwrap to base env to get lane mappings
    base_env = env.unwrapped
    # Navigate through wrappers to actual SumoMultiAgentEnv
    actual_env = _unwrap_to_sumo(base_env)
    tls_ids  = actual_env.possible_agents
    tls_lanes_in  = actual_env.tls_lanes
    tls_lanes_out = actual_env.tls_outgoing_lanes
    tls_lanes = {}
    for tid in tls_ids:
        tls_lanes[tid] = {"in": set(tls_lanes_in[tid]),
                          "out": set(tls_lanes_out.get(tid, []))}

    passed = {tid: set() for tid in tls_ids}
    rows = []
    prev_step = 0

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)

        # Current sim step
        try:
            cur_step = actual_env.sim_step
        except Exception:
            cur_step = prev_step + 15  # fallback estimate

        # Track passing vehicles
        try:
            for tid in tls_ids:
                for lane in tls_lanes[tid]["out"]:
                    try:
                        for vid in traci.lane.getLastStepVehicleIDs(lane):
                            passed[tid].add(vid)
                    except Exception:
                        pass
        except Exception:
            pass

        # Check if we crossed a metric interval boundary
        for boundary in range(((prev_step // METRIC_INTERVAL) + 1) * METRIC_INTERVAL,
                              cur_step + 1, METRIC_INTERVAL):
            if boundary > SIM_DURATION:
                break
            for tid in tls_ids:
                total_wait = 0.0
                total_queue = 0
                for lane in tls_lanes[tid]["in"]:
                    try:
                        total_wait  += traci.lane.getWaitingTime(lane)
                        total_queue += traci.lane.getLastStepHaltingNumber(lane)
                    except Exception:
                        pass
                rows.append({
                    "controller":   "PPO",
                    "scenario":     scenario_name,
                    "step":         boundary,
                    "tls_id":       tid,
                    "waiting_time": total_wait,
                    "queue_length": total_queue,
                    "throughput":   len(passed[tid]),
                })

        prev_step = cur_step

        if all(dones):
            done = True

    env.close()
    return rows


def _unwrap_to_sumo(env_obj):
    """Chase .env / .par_env / .aec_env / .venv attributes until we find SumoMultiAgentEnv."""
    from sumo_env import SumoMultiAgentEnv
    visited = set()
    queue = [env_obj]
    while queue:
        obj = queue.pop(0)
        obj_id = id(obj)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        if isinstance(obj, SumoMultiAgentEnv):
            return obj
        # Try common wrapper attributes
        for attr in ('env', 'par_env', 'aec_env', 'venv', 'envs', 'vec_envs'):
            child = getattr(obj, attr, None)
            if child is not None:
                if isinstance(child, (list, tuple)):
                    queue.extend(child)
                else:
                    queue.append(child)
    raise RuntimeError("Could not find SumoMultiAgentEnv inside the wrapper stack")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_comparison(df):
    """Generate grouped bar charts comparing PPO vs Fixed-time across scenarios."""
    # Focus on target intersections only
    df_target = df[df["tls_id"].isin(TARGET_TLS)].copy()

    # ---- Aggregate: average over all time steps and target TLS per (controller, scenario) ----
    agg = df_target.groupby(["controller", "scenario"]).agg(
        avg_waiting_time = ("waiting_time", "mean"),
        avg_queue_length = ("queue_length", "mean"),
        total_throughput = ("throughput", "max"),   # max since throughput is cumulative
    ).reset_index()

    # Throughput: sum max across target TLS
    tp = df_target.groupby(["controller", "scenario", "tls_id"])["throughput"].max().reset_index()
    tp = tp.groupby(["controller", "scenario"])["throughput"].sum().reset_index()
    tp.rename(columns={"throughput": "total_throughput"}, inplace=True)

    agg = agg.drop(columns=["total_throughput"]).merge(tp, on=["controller", "scenario"])

    # Scenario order
    scenario_order = ["Morning", "Midday", "Evening"]
    controllers = ["Fixed-time", "PPO"]
    colors = {"Fixed-time": "#5B9BD5", "PPO": "#ED7D31"}

    metrics = [
        ("avg_waiting_time", "Average Waiting Time (s)", "lower is better"),
        ("avg_queue_length", "Average Queue Length (vehicles)", "lower is better"),
        ("total_throughput", "Total Throughput (vehicles)", "higher is better"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("PPO vs Fixed-Time Control — Target Intersections (257288852 & 269822794)",
                 fontsize=14, fontweight='bold', y=1.02)

    x = np.arange(len(scenario_order))
    width = 0.35

    for ax, (col, ylabel, note) in zip(axes, metrics):
        for i, ctrl in enumerate(controllers):
            subset = agg[agg["controller"] == ctrl].set_index("scenario").reindex(scenario_order)
            vals = subset[col].fillna(0).values
            bars = ax.bar(x + i * width, vals, width, label=ctrl, color=colors[ctrl],
                          edgecolor='white', linewidth=0.5)
            # Value labels on top
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.1f}", ha='center', va='bottom', fontsize=9)

        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(scenario_order, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{ylabel}\n({note})", fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig("comparison_plot.png", dpi=150, bbox_inches='tight')
    print("\n>> Plot saved to comparison_plot.png")
    plt.show()

    # ---- Also plot per-intersection detail ----
    plot_per_intersection(df_target, scenario_order, controllers, colors)

    # ---- Print summary table ----
    print("\n" + "=" * 80)
    print("SUMMARY TABLE (Target Intersections)")
    print("=" * 80)
    print(agg.to_string(index=False))
    print("=" * 80)


def plot_per_intersection(df, scenario_order, controllers, colors):
    """One figure per target intersection showing the 3 metrics."""
    for tls_id in TARGET_TLS:
        df_tls = df[df["tls_id"] == tls_id]

        agg = df_tls.groupby(["controller", "scenario"]).agg(
            avg_waiting_time=("waiting_time", "mean"),
            avg_queue_length=("queue_length", "mean"),
            total_throughput=("throughput", "max"),
        ).reset_index()

        metrics = [
            ("avg_waiting_time", "Avg Waiting Time (s)"),
            ("avg_queue_length", "Avg Queue Length"),
            ("total_throughput", "Throughput (vehicles)"),
        ]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle(f"Intersection {tls_id}", fontsize=13, fontweight='bold')

        x = np.arange(len(scenario_order))
        width = 0.35

        for ax, (col, ylabel) in zip(axes, metrics):
            for i, ctrl in enumerate(controllers):
                subset = agg[agg["controller"] == ctrl].set_index("scenario").reindex(scenario_order)
                vals = subset[col].fillna(0).values
                bars = ax.bar(x + i * width, vals, width, label=ctrl, color=colors[ctrl],
                              edgecolor='white', linewidth=0.5)
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                            f"{val:.1f}", ha='center', va='bottom', fontsize=8)
            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(scenario_order, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        fname = f"comparison_{tls_id}.png"
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        print(f">> Per-intersection plot saved to {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="PPO vs Fixed-Time Comparison")
    parser.add_argument("--gui", action="store_true", help="Run simulations with SUMO GUI")
    parser.add_argument("--skip-sim", action="store_true",
                        help="Skip simulation — only plot from existing CSV")
    args = parser.parse_args()

    if args.skip_sim:
        if not os.path.exists(CSV_OUTPUT):
            sys.exit(f"No cached CSV found at {CSV_OUTPUT}. Run without --skip-sim first.")
        df = pd.read_csv(CSV_OUTPUT)
        plot_comparison(df)
        return

    all_rows = []

    for scenario_name, route_file in SCENARIOS.items():
        if not os.path.exists(route_file):
            print(f"WARNING: {route_file} not found, skipping {scenario_name}")
            continue

        # --- Baseline ---
        print(f"\n{'='*60}")
        print(f"  Running BASELINE (Fixed-time) — {scenario_name}")
        print(f"{'='*60}")
        rows = run_baseline(scenario_name, route_file, gui=args.gui)
        all_rows.extend(rows)
        print(f"  => Collected {len(rows)} data points")

        # --- PPO ---
        print(f"\n{'='*60}")
        print(f"  Running PPO Model — {scenario_name}")
        print(f"{'='*60}")
        rows = run_ppo(scenario_name, route_file, gui=args.gui)
        all_rows.extend(rows)
        print(f"  => Collected {len(rows)} data points")

    # Save all metrics
    df = pd.DataFrame(all_rows)
    df.to_csv(CSV_OUTPUT, index=False)
    print(f"\n>> All metrics saved to {CSV_OUTPUT}")

    # Plot
    plot_comparison(df)


if __name__ == "__main__":
    main()
