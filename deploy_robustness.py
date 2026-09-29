"""Robustness of the distributed controller, measured like everything else.

Runs the real distributed system - one bridge plus one OS process per junction,
talking over TCP and UDP - under degraded conditions, and scores every episode
with the same tripinfo metrics as evaluate_metrics.py:

    all10    every controller up, every link clean
    loss50   every inter-junction message dropped with probability 0.5
    down2    two controllers never start (257287343, 269822794); those
             junctions run the bridge's hold-the-green fallback
    down10   no controller at all - the whole network on the fallback

The output CSV has the same long format as results_*.csv (method = condition),
so the paired tests come from analyze_results.py unchanged:

    py deploy_topology.py --run-name MAPPO_independent_phase
    py -u deploy_robustness.py
    py analyze_results.py --csv results_robustness.csv --reference all10

Two conditions double as end-to-end validation, and the run reports both:
`all10` must reproduce the centralized evaluation of the same model exactly
(same seed, synchronous bridge), and `down10` must reproduce the `Fixed-time`
row, because the fallback IS that controller. If either drifts, the distributed
path is not running the controller that was measured.

The CSV is appended after every episode and a rerun skips episodes already in
it, so a crash or a restart costs one episode rather than the whole run.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

from compare_algorithms import BASE_SEEDS
from deploy_topology import load
from traffic_metrics import parse_tripinfo, summarize_tripinfo

SCENARIOS = ["morning", "midday", "evening"]
DOWN2 = ["257287343", "269822794"]
FIELDS = ["method", "scenario", "seed", "metric", "value"]


def conditions(topo):
    return {
        "all10": [],
        "loss50": ["--drop-rate", "0.5"],
        "down2": ["--kill", ",".join(DOWN2)],
        "down10": ["--kill", ",".join(topo["agent_order"])],
    }


def done_episodes(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {(r["method"], r["scenario"], int(r["seed"])) for r in csv.DictReader(f)}


def run_episode(topology, route_idx, seed, extra, scratch):
    summary = os.path.join(scratch, "_robust_summary.json")
    trip = os.path.join(scratch, "_robust_tripinfo.xml")
    for p in (summary, trip):
        if os.path.exists(p):
            os.remove(p)
    cmd = [sys.executable, "-u", "deploy_run.py", "--topology", topology,
           "--no-dashboard", "--route-idx", str(route_idx), "--seed", str(seed),
           "--summary-out", summary, "--tripinfo-out", trip] + extra
    rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(summary) or not os.path.exists(trip):
        raise RuntimeError(f"distributed run failed (exit {rc}): {' '.join(cmd)}")
    with open(summary) as f:
        s = json.load(f)
    metrics = summarize_tripinfo(parse_tripinfo(trip))
    metrics["reward"] = s["reward"]
    fallbacks = sum(n.get("fallbacks", 0) for n in s["nodes"].values())
    return metrics, fallbacks


def reference_rows(path, method):
    """{(scenario, seed): {metric: value}} for one method of a results CSV."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == method:
                out.setdefault((r["scenario"], int(r["seed"])), {})[r["metric"]] = float(r["value"])
    return out


def matches(got, ref, keys=("reward", "corridor_travel_time", "network_total_delay",
                            "throughput", "unfinished")):
    return ref is not None and all(abs(got[k] - ref[k]) < 1e-6 for k in keys if k in ref)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--topology", default="deploy_topology.json")
    p.add_argument("--n-seeds", type=int, default=8)
    p.add_argument("--only", default="", help="comma-separated conditions")
    p.add_argument("--csv-out", default="results_robustness.csv")
    p.add_argument("--reference-csv", default=None,
                   help="CSV holding the centralized rows all10/down10 must reproduce "
                        "(default: results_phase.csv or results_metrics.csv by action space)")
    p.add_argument("--scratch", default="run_logs")
    args = p.parse_args()

    topo = load(args.topology)
    conds = conditions(topo)
    wanted = [c.strip() for c in args.only.split(",") if c.strip()] or list(conds)
    unknown = set(wanted) - set(conds)
    if unknown:
        raise SystemExit(f"unknown condition(s): {sorted(unknown)}")
    os.makedirs(args.scratch, exist_ok=True)

    # what the two validation conditions must reproduce
    ref_csv = args.reference_csv or (
        "results_phase.csv" if topo.get("action_mode") == "phase" else "results_metrics.csv")
    run_name = os.path.basename(os.path.dirname(topo["full_model"])) if topo.get("full_model") else None
    ref_model = reference_rows(ref_csv, run_name) if run_name else {}
    ref_fixed = reference_rows(ref_csv, "Fixed-time")

    seeds = BASE_SEEDS[:args.n_seeds]
    done = done_episodes(args.csv_out)
    todo = [(c, i, s) for c in wanted for i in range(len(SCENARIOS)) for s in seeds
            if (c, SCENARIOS[i], s) not in done]
    print(f">> {run_name} ({topo.get('action_mode')}), {len(wanted)} condition(s) x "
          f"{len(SCENARIOS)} scenarios x {len(seeds)} seeds; "
          f"{len(todo)} to run, {len(done)} already in {args.csv_out}")
    print(f">> validation: all10 vs {run_name} and down10 vs Fixed-time, both from {ref_csv}\n")

    new_file = not os.path.exists(args.csv_out)
    checks = {"all10": [0, 0], "down10": [0, 0]}
    t0 = time.time()
    with open(args.csv_out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(FIELDS)
        for k, (cond, ri, seed) in enumerate(todo, 1):
            scen = SCENARIOS[ri]
            metrics, fallbacks = run_episode(args.topology, ri, seed, conds[cond], args.scratch)
            for m, v in sorted(metrics.items()):
                w.writerow([cond, scen, seed, m, v])
            f.flush()      # one episode at a time: a crash costs one episode

            note = ""
            if cond in checks:
                ref = (ref_model if cond == "all10" else ref_fixed).get((scen, seed))
                ok = matches(metrics, ref)
                checks[cond][0] += ok
                checks[cond][1] += 1
                note = "  reproduces reference" if ok else "  !! DIFFERS from reference"
            eta = (time.time() - t0) / k * (len(todo) - k) / 60
            print(f"[{k:>3}/{len(todo)}] {cond:<7}{scen:<8}{seed}  corridor "
                  f"{metrics['corridor_travel_time']:6.1f}s  delay "
                  f"{metrics['network_total_delay'] / 3600:5.1f} veh-h  "
                  f"fallback steps {fallbacks:>4}{note}   (~{eta:.0f} min left)", flush=True)

    for cond, (ok, n) in checks.items():
        if n:
            print(f">> {cond}: {ok}/{n} episodes reproduce the reference exactly")
    if any(ok != n for ok, n in checks.values()):
        print(">> !! a validation condition drifted - the distributed path is not "
              "running the controller that was measured")
        return 1
    print(f"\n>> next: py analyze_results.py --csv {args.csv_out} --reference all10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
