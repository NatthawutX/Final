"""
Watch any controller drive the ten lights in SUMO-GUI, on a pinned episode.

Any method the evaluator knows can be shown - a learned model (a directory
under models_mappo/ or models_vdn/, cyclic or phase-selection) or one of the
no-RL controllers (Fixed-time, Always-switch, MaxPressure, SOTL) - and the
episode is pinned by scenario AND SUMO seed. Two runs with the same
--scenario/--seed therefore see the same vehicles at the same times, which is
what makes two screen recordings comparable side by side.

The episode is played through evaluate_metrics.run_episode, the function that
produced the result CSVs, and its metrics are printed at the end next to the
row the CSV holds for the same (method, scenario, seed). A match means what
was on screen is the episode the thesis reports, not a lookalike.

The action space is read off the checkpoint (2 outputs = cyclic, 4 = phase)
and the action mask is set by the same predict function the evaluator uses,
so a phase model is shown making the decisions it was scored on.

    py evaluate_mappo.py --gui --method MAPPO_independent_phase --scenario evening
    py evaluate_mappo.py --gui --method Always-switch --scenario evening
    py evaluate_mappo.py --gui --method QMIX_phase --scenario evening --seed 10002
    py evaluate_mappo.py --gui --method MAPPO_independent_phase --demand x2   # heavy traffic
    py evaluate_mappo.py --method Always-switch        # no window: just check the numbers

In the GUI, the delay slider slows playback; View > "Color vehicles by" >
"by speed" makes the queues stand out. A view saved from the GUI
(Edit > Visualization > save) can be reloaded with --gui-settings.
"""
import argparse
import csv
import os

import torch

from compare_algorithms import BASE_SEEDS
from evaluate_metrics import (SCENARIO_NAMES, build_method_registry, checkpoint_action_dim,
                              resolve_mappo_path, resolve_vdn_path, run_episode)
from sumo_env import env_creator
from traffic_metrics import METRIC_SPEC, format_metric

SB3_LABELS = ("IPPO", "IA2C", "IDQN", "IQRDQN")

# where the evaluator wrote each (action space, demand level). Since
# 2026-10-04 sumo_env owns the light (own_light=True), so only the result sets
# measured on the fixed light can be reproduced here; the older CSVs
# (results_phase.csv, results_phase_300k.csv, ...) need own_light=False.
RESULT_CSV = {("phase", ""): "results_fix_300k.csv",
              ("cyclic", ""): "results_cyclic_fix_300k.csv",
              ("phase", "x1.5"): "results_demand_fix_x1.5.csv",
              ("phase", "x2"): "results_demand_fix_x2.csv"}
EXTRA_CSVS = ["results_budget_fix_150k.csv"]


def action_mode_for(method, requested):
    """cyclic / phase for this method: asked for, or read off its checkpoint."""
    if requested != "auto":
        return requested
    if method in SB3_LABELS:
        return "cyclic"                  # train_sb3.py cannot build a phase env
    path = resolve_mappo_path(method) or resolve_vdn_path(method)
    if path is None:
        # a no-RL controller: phase selection is where MaxPressure is the
        # published algorithm, and the other three are identical in both
        return "phase"
    return "cyclic" if checkpoint_action_dim(path) == 2 else "phase"


def reported_row(action_mode, demand, method, scenario, seed):
    """{metric: value} the result CSVs hold for this episode, and which file."""
    files = [RESULT_CSV.get((action_mode, demand))] + (EXTRA_CSVS if not demand else [])
    for path in files:
        if not path or not os.path.exists(path):
            continue
        row = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] == method and r["scenario"] == scenario and int(r["seed"]) == seed:
                    row[r["metric"]] = float(r["value"])
        if row:
            return row, path
    return None, None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--method", type=str, default=None,
                   help="A model directory name (e.g. MAPPO_independent_phase, QMIX_phase) "
                        "or Fixed-time / Always-switch / MaxPressure / SOTL")
    p.add_argument("--run-name", type=str, default=None, help="Same as --method (older name)")
    p.add_argument("--scenario", choices=SCENARIO_NAMES, default="evening",
                   help="Time of day; evening is the busiest, so differences show most")
    p.add_argument("--route-idx", type=int, default=None, help="0/1/2, overrides --scenario")
    p.add_argument("--seed", type=int, default=BASE_SEEDS[0],
                   help=f"SUMO seed; the evaluation used {BASE_SEEDS[0]}-{BASE_SEEDS[-1]}")
    p.add_argument("--demand", choices=["", "x1.5", "x2"], default="",
                   help="Demand-scaled route set (generate_routes.py --demand-scale)")
    p.add_argument("--action-mode", choices=["auto", "cyclic", "phase"], default="auto",
                   help="auto = read it off the checkpoint (phase for the no-RL controllers)")
    p.add_argument("--gui", action="store_true", help="Show the simulation in SUMO-GUI")
    p.add_argument("--delay", type=int, default=0,
                   help="GUI delay per simulated second, in ms (also adjustable in the window)")
    p.add_argument("--gui-settings", type=str, default=None,
                   help="View settings file saved from SUMO-GUI (zoom, colours)")
    args = p.parse_args()

    method = args.method or args.run_name
    if not method:
        p.error("--method is required, e.g. --method MAPPO_independent_phase")
    scenario_idx = args.route_idx if args.route_idx is not None else SCENARIO_NAMES.index(args.scenario)
    scenario = SCENARIO_NAMES[scenario_idx]
    action_mode = action_mode_for(method, args.action_mode)

    sfx = f"_{args.demand}" if args.demand else ""
    route_file = ",".join(f"routes_{s}{sfx}.rou.xml" for s in SCENARIO_NAMES)

    extra = []
    if args.gui:
        # --quit-on-end closes the window when the hour is over, which is what
        # makes SUMO flush the tripinfo file the metrics are read from
        extra = ["--delay", str(args.delay), "--quit-on-end", "true"]
        if args.gui_settings:
            extra += ["--gui-settings-file", args.gui_settings]

    env_config = {"net_file": "map.net.xml", "route_file": route_file,
                  "sim_max_time": 3600, "action_mode": action_mode,
                  "use_gui": args.gui, "extra_sumo_args": extra}
    env = env_creator(env_config)
    n_actions = env.action_spaces[env.possible_agents[0]].n

    registry = build_method_registry(torch.device("cpu"), n_actions=n_actions)
    if method not in registry:
        env.close()
        raise SystemExit(f"'{method}' is not available in the {action_mode} action space. "
                         f"Available: {', '.join(sorted(registry))}")
    predict_fn = registry[method](env)

    print(f"\n>> {method}  |  {action_mode} action space  |  {scenario}, seed {args.seed}"
          f"{'  |  demand ' + args.demand if args.demand else ''}")
    if args.gui:
        print(">> SUMO-GUI is driven step by step from here; the window closes itself at the end.")

    os.makedirs("run_logs", exist_ok=True)
    tripinfo = os.path.join("run_logs", "_viewer_tripinfo.xml")
    try:
        metrics = run_episode(env, predict_fn, scenario_idx, args.seed, tripinfo)
    except KeyboardInterrupt:
        print("\n>> Stopped by user - no metrics for a partial episode.")
        env.close()
        return
    env.close()

    reported, source = reported_row(action_mode, args.demand, method, scenario, args.seed)
    print(f"\n{'metric':<28}{'this run':>14}{'reported':>14}")
    worst = 0.0
    for key, label, _ in METRIC_SPEC:
        got = metrics.get(key, float("nan"))
        ref = reported.get(key) if reported else None
        shown = format_metric(key, ref) if ref is not None else "-"
        print(f"{label:<28}{format_metric(key, got):>14}{shown:>14}")
        if ref is not None:
            worst = max(worst, abs(got - ref))
    if reported is None:
        print("\n>> This episode is not in any result CSV, so there is nothing to check against.")
    elif worst == 0.0:
        print(f"\n>> Identical to the reported episode in {source}.")
    else:
        print(f"\n>> DIFFERS from {source} (largest gap {worst:.4g}) - "
              f"what was shown is not the reported episode.")


if __name__ == "__main__":
    main()
