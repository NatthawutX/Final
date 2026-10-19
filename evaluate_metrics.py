"""
Phase G evaluation: score every trained policy on traffic-engineering metrics
(corridor travel time, stops per vehicle, spillback, total network delay)
instead of only on the RL reward.

Runs the SAME policies, scenarios and fixed SUMO seeds as compare_algorithms.py
- so the two tables are directly comparable, and a method that wins on reward
but loses on corridor travel time is immediately visible as such.

Usage:
    python evaluate_metrics.py --n-seeds 5
    python evaluate_metrics.py --n-seeds 3 --methods "Fixed-time,IA2C,MAPPO_lowent"
"""
import argparse
import os
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from mappo_model import _infer_act_dim

from sumo_env import env_creator
from compare_algorithms import (BASE_SEEDS, make_mappo_predict_fn, make_ma2c_predict_fn,
                                make_sb3_predict_fn, make_fixed_time_predict_fn,
                                make_always_switch_predict_fn,
                                make_maxpressure_predict_fn, make_sotl_predict_fn)
from traffic_metrics import (SpillbackMonitor, parse_tripinfo, summarize_tripinfo,
                             METRIC_SPEC, format_metric)

SCENARIO_NAMES = ["morning", "midday", "evening"]


def wait_for_tripinfo(path, timeout=30.0):
    """Block until SUMO has finished flushing the tripinfo file.

    env.close() closes the traci socket but does not wait for the SUMO
    subprocess to exit and finish writing, so parsing immediately can read a
    truncated file. Poll until the XML has its closing root tag.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            try:
                ET.parse(path)
                return True
            except ET.ParseError:
                pass  # still being written
        time.sleep(0.2)
    return False


def run_episode(eval_env, predict_fn, route_idx, seed, tripinfo_path):
    """One deterministic episode, collecting BOTH the RL reward and the Phase G
    metrics from the same run (so the two views can never disagree about which
    episode they describe)."""
    if os.path.exists(tripinfo_path):
        os.remove(tripinfo_path)

    # read by reset() when it builds the SUMO command line
    eval_env.tripinfo_file = tripinfo_path

    obs_dict, _ = eval_env.reset(seed=seed, options={"route_idx": route_idx})
    monitor = SpillbackMonitor(eval_env)

    reward_total = 0.0
    while eval_env.agents:
        actions = predict_fn(obs_dict)
        obs_dict, rewards, terms, truncs, infos = eval_env.step(actions)
        reward_total += float(np.mean(list(rewards.values())))
        monitor.sample()

    # force SUMO to exit so the tripinfo file is flushed and complete
    eval_env.close()
    if not wait_for_tripinfo(tripinfo_path):
        print(f"   !! tripinfo not written for seed {seed} - metrics will be n/a")

    metrics = summarize_tripinfo(parse_tripinfo(tripinfo_path))
    metrics.update(monitor.result())
    metrics["reward"] = reward_total
    return metrics


def eval_method(predict_fn_factory, env_config, n_seeds, tripinfo_path,
                on_episode=None, skip=()):
    """Returns {scenario_idx: [metrics_dict_per_seed, ...]}.

    on_episode(scenario_idx, seed, metrics) is called as each episode finishes,
    so the caller can write it out immediately; (scenario_idx, seed) pairs in
    `skip` are not run at all (already on disk from an interrupted run).
    """
    eval_env = env_creator(env_config)
    predict_fn = predict_fn_factory(eval_env)
    seeds = BASE_SEEDS[:n_seeds]

    out = {}
    for i in range(len(eval_env.route_files)):
        out[i] = []
        for s in seeds:
            if (i, s) in skip:
                continue
            m = run_episode(eval_env, predict_fn, i, s, tripinfo_path)
            out[i].append(m)
            if on_episode is not None:
                on_episode(i, s, m)
    eval_env.close()
    return out


def resolve_sb3_path(algo):
    d = f"models_sb3/{algo}"
    for candidate in ("best_model.zip", f"{algo}_final.zip"):
        p = os.path.join(d, candidate)
        if os.path.exists(p):
            return p
    return None


def resolve_mappo_path(run_name):
    d = f"models_mappo/{run_name}"
    for candidate in ("best_actor.pt", "mappo_actor_final.pt"):
        p = os.path.join(d, candidate)
        if os.path.exists(p):
            return p
    return None


def resolve_vdn_path(run_name):
    """VDN/QMIX checkpoints load through make_mappo_predict_fn unchanged.

    Not a coincidence and not a hack: a value-decomposition agent acts by
    taking argmax over its per-agent Q values, and load_actor + act(
    deterministic=True) takes argmax over the network's outputs. Same network
    layout (mappo_model.PerAgentMLPs), same argmax, so the evaluation path is
    literally identical - which also means the comparison cannot be biased by
    the two families being driven through different code.
    """
    d = f"models_vdn/{run_name}"
    for candidate in ("best_actor.pt", "qnet_final.pt"):
        p = os.path.join(d, candidate)
        if os.path.exists(p):
            return p
    return None


def checkpoint_action_dim(path):
    """How many actions the saved actor was trained with, or None if unreadable.

    A cyclic checkpoint ends in a 2-unit layer and a phase-selection one in a
    4-unit layer, so the file itself says which action space it belongs to.
    """
    try:
        state = torch.load(path, map_location="cpu")
        mode = "independent" if any(k.startswith("actors.") for k in state) else "shared"
        return _infer_act_dim(state, mode)
    except Exception:
        return None


def build_method_registry(device, n_actions=None):
    """label -> factory(eval_env) -> predict_fn, for every model present on disk.

    n_actions filters out checkpoints belonging to the other action space.
    Both sets live side by side under models_mappo/ and models_vdn/, and a
    cyclic actor simply cannot act in a phase-selection env - its output layer
    is the wrong size. Skipped models are named on stdout rather than dropped
    quietly, because "my model is missing from the results" should never be
    something you have to discover from the CSV.
    """
    registry = {}
    skipped = []
    registry["Fixed-time"] = make_fixed_time_predict_fn
    # control condition: the degenerate 15s cycle that a collapsed policy
    # reduces to (see make_always_switch_predict_fn)
    registry["Always-switch"] = make_always_switch_predict_fn
    # reference controllers from the literature, in LibSignal's formulation
    registry["MaxPressure"] = make_maxpressure_predict_fn
    registry["SOTL"] = make_sotl_predict_fn

    for algo, label in [("PPO", "IPPO"), ("A2C", "IA2C"),
                        ("DQN", "IDQN"), ("QRDQN", "IQRDQN")]:
        path = resolve_sb3_path(algo)
        if not path:
            continue
        # train_sb3.py builds its env through SuperSuit and has no
        # --action-mode, so every SB3 model is Discrete(2). Read as phase
        # indices it could only ever select phases 0 and 1 - a silently
        # crippled controller rather than a comparison.
        if n_actions is not None and n_actions != 2:
            skipped.append((label, 2))
            continue
        registry[label] = (lambda p, a: (lambda env: make_sb3_predict_fn(p, a, env)))(path, algo)

    import glob
    for d in sorted(glob.glob("models_mappo/*")):
        if not os.path.isdir(d):
            continue
        run_name = os.path.basename(d)
        path = resolve_mappo_path(run_name)
        if path:
            got = checkpoint_action_dim(path)
            if n_actions is not None and got is not None and got != n_actions:
                skipped.append((run_name, got))
                continue
            registry[run_name] = (lambda p: (lambda env: make_mappo_predict_fn(p, env, device)))(path)

    for d in sorted(glob.glob("models_vdn/*")):
        if not os.path.isdir(d):
            continue
        run_name = os.path.basename(d)
        path = resolve_vdn_path(run_name)
        if path:
            got = checkpoint_action_dim(path)
            if n_actions is not None and got is not None and got != n_actions:
                skipped.append((run_name, got))
                continue
            registry[run_name] = (lambda p: (lambda env: make_mappo_predict_fn(p, env, device)))(path)

    # MA2C (Chu et al. 2020, train_ma2c.py): recurrent, carries its own state
    # between decisions; the checkpoint records its action-space size.
    for d in sorted(glob.glob("models_ma2c/*")):
        path = os.path.join(d, "best_ma2c.pt")
        if not os.path.isfile(path):
            continue
        run_name = os.path.basename(d)
        got = torch.load(path, map_location="cpu")["n_a"]
        if n_actions is not None and got != n_actions:
            skipped.append((run_name, got))
            continue
        registry[run_name] = (lambda p: (lambda env: make_ma2c_predict_fn(p, env, device)))(path)

    if skipped:
        print(f">> skipping {len(skipped)} checkpoint(s) trained for a different "
              f"action space (this run needs {n_actions} actions):")
        for run_name, got in skipped:
            print(f"     {run_name} ({got} actions)")

    return registry


def print_table(metric_name, label, lower_is_better, results):
    print(f"\n### {label}  ({'lower' if lower_is_better else 'higher'} is better)")
    header = f"{'Method':<16}" + "".join(f"{s:>14}" for s in SCENARIO_NAMES) + f"{'overall':>14}"
    print(header)
    print("-" * len(header))

    for method, per_scenario in results.items():
        row = f"{method:<16}"
        pooled = []
        for i in range(len(SCENARIO_NAMES)):
            vals = [m[metric_name] for m in per_scenario[i]]
            vals = [v for v in vals if v == v]  # drop NaN
            pooled.extend(vals)
            row += f"{format_metric(metric_name, np.mean(vals) if vals else float('nan')):>14}"
        row += f"{format_metric(metric_name, np.mean(pooled) if pooled else float('nan')):>14}"
        print(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-seeds", type=int, default=5,
                        help=f"SUMO seeds per scenario (max {len(BASE_SEEDS)}, shared across all methods)")
    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated subset of method labels to run (default: everything found on disk)")
    parser.add_argument("--tripinfo-dir", type=str, default="run_logs",
                        help="Scratch directory for the per-episode tripinfo file")
    parser.add_argument("--action-mode", type=str, default="cyclic",
                        choices=["cyclic", "phase"],
                        help="Action space to evaluate in. Learned checkpoints only "
                             "load in the mode they were trained on - a cyclic actor "
                             "has 2 outputs and a phase actor has 4.")
    parser.add_argument("--csv-out", type=str, default="results_metrics.csv",
                        help="Raw per-episode metrics, read by analyze_results.py "
                             "for the significance tests and figures")
    parser.add_argument("--route-file", type=str,
                        default="routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
                        help="The three scenario route files, in morning,midday,evening "
                             "order - e.g. a demand-scaled set from generate_routes.py "
                             "--demand-scale. Rows are still labelled by scenario name.")
    parser.add_argument("--resume", action="store_true",
                        help="Keep the rows already in --csv-out and run only the "
                             "(method, scenario, seed) episodes that are missing. Without "
                             "it the file is started afresh, as before.")
    args = parser.parse_args()
    if len(args.route_file.split(",")) != len(SCENARIO_NAMES):
        raise SystemExit(f"--route-file needs {len(SCENARIO_NAMES)} comma-separated files "
                         f"({', '.join(SCENARIO_NAMES)})")

    n_seeds = min(args.n_seeds, len(BASE_SEEDS))
    os.makedirs(args.tripinfo_dir, exist_ok=True)
    tripinfo_path = os.path.join(args.tripinfo_dir, "_tripinfo_scratch.xml")

    env_config = {
        "net_file": "map.net.xml",
        "route_file": args.route_file,
        "sim_max_time": 3600,
        "action_mode": args.action_mode,
    }
    device = torch.device("cpu")

    # Ask the env how big the action space is rather than hardcoding it, then
    # keep only the checkpoints that match. One throwaway SUMO start.
    _probe = env_creator(env_config)
    n_actions = _probe.action_spaces[_probe.possible_agents[0]].n
    _probe.close()
    print(f">> action_mode={args.action_mode}, {n_actions} actions")

    registry = build_method_registry(device, n_actions=n_actions)
    if args.methods:
        wanted = [m.strip() for m in args.methods.split(",")]
        missing = [m for m in wanted if m not in registry]
        if missing:
            print(f">> Requested but not found on disk: {', '.join(missing)}")
        registry = {k: v for k, v in registry.items() if k in wanted}

    print(f">> Phase G evaluation: {len(registry)} methods x {len(SCENARIO_NAMES)} scenarios "
          f"x {n_seeds} seeds = {len(registry) * len(SCENARIO_NAMES) * n_seeds} episodes")

    # Rows are written as each episode finishes, not once at the end: a
    # crash two hours into a sweep used to lose every episode, because the
    # whole CSV was only written after the last method. The row order is the
    # same as before (method, scenario, seed, metric), so a run that is not
    # interrupted produces the same file it always did.
    import csv
    done = set()
    if args.csv_out and args.resume and os.path.exists(args.csv_out):
        with open(args.csv_out, newline="") as f:
            done = {(r["method"], r["scenario"], int(r["seed"])) for r in csv.DictReader(f)}
        print(f">> --resume: {len(done)} episodes already in {args.csv_out}")
    csv_file = None
    if args.csv_out:
        append = args.resume and os.path.exists(args.csv_out)
        csv_file = open(args.csv_out, "a" if append else "w", newline="")
        writer = csv.writer(csv_file)
        if not append:
            writer.writerow(["method", "scenario", "seed", "metric", "value"])
            csv_file.flush()

    results = {}
    seeds = BASE_SEEDS[:n_seeds]
    try:
        for label, factory in registry.items():
            skip = {(i, s) for i, name in enumerate(SCENARIO_NAMES) for s in seeds
                    if (label, name, s) in done}
            if len(skip) == len(SCENARIO_NAMES) * len(seeds):
                print(f">> {label}: all episodes already on disk, skipped")
                continue
            print(f">> Evaluating {label}..." + (f" ({len(skip)} episodes already on disk)" if skip else ""))

            def write_episode(i, s, metrics, label=label):
                if csv_file is None:
                    return
                for metric_name, value in metrics.items():
                    writer.writerow([label, SCENARIO_NAMES[i], s, metric_name, value])
                csv_file.flush()

            results[label] = eval_method(factory, env_config, n_seeds, tripinfo_path,
                                         on_episode=write_episode, skip=skip)
    finally:
        if csv_file is not None:
            csv_file.close()

    # The summary tables are printed from the CSV when there is one, so a
    # resumed run reports every episode, not only the ones it just ran.
    if args.csv_out:
        results = {}
        with open(args.csv_out, newline="") as f:
            rows = list(csv.DictReader(f))
        per = {}
        for r in rows:
            if r["method"] not in registry:
                continue
            key = (r["method"], SCENARIO_NAMES.index(r["scenario"]), int(r["seed"]))
            per.setdefault(key, {})[r["metric"]] = float(r["value"])
        for (m, i, s), metrics in sorted(per.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            results.setdefault(m, {k: [] for k in range(len(SCENARIO_NAMES))})[i].append(metrics)

    print("\n" + "=" * 74)
    print("PHASE G: traffic-engineering metrics")
    print("=" * 74)
    for metric_name, label, lower_is_better in METRIC_SPEC:
        print_table(metric_name, label, lower_is_better, results)

    if args.csv_out:
        print(f"\n>> Raw per-episode metrics written to {args.csv_out}")
        print(f">> Significance tests and figures: python analyze_results.py")

    print("\n" + "=" * 74)
    print(f"({n_seeds} fixed SUMO seeds per scenario, mean across seeds)")
    print("corridor  = the ~380 veh/h routed through all 6 arterial intersections")
    print("spillback = % of (lane, 15s-sample) pairs where the standing queue")
    print("            reached >=85% of the lane, i.e. backed into the junction upstream")


if __name__ == "__main__":
    main()
