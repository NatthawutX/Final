"""Retrain every model in sequence on the current route files.

Sequential on purpose: this machine has 4 logical cores and each training run
already spawns two training SUMO instances plus an eval instance, so two runs
at once make both slower and neither finishes sooner.

Ordered by how much the thesis needs the result, so an interrupted sweep still
leaves the important models trained:

    1. MAPPO_independent  the product - ten separate brains
    2. MAPPO_shared       the "one brain" comparison the advisor asked for
    3. VDN, 4. QMIX       value decomposition
    5. MAPPO_team         reward-mode ablation (the worst setting)
    6. MAPPO_mixed        reward-mode ablation
    7. IA2C               independent learner with no coordination at all

Usage:
    py -u train_all.py                     # everything, in order
    py -u train_all.py --only MAPPO_independent,MAPPO_shared
    py -u train_all.py --timesteps 50000   # shorter sweep
    py -u train_all.py --dry-run

Each run's console output goes to train_logs/<name>.log. A run that fails is
recorded and the sweep continues - one bad model should not cost the night.
"""
import argparse
import os
import subprocess
import sys
import time

LOG_DIR = "train_logs"

# (name, script, extra args) - timesteps is appended per run
RUNS = [
    ("MAPPO_independent", "train_mappo.py", ["--actor-mode", "independent",
                                             "--reward-mode", "local"]),
    ("MAPPO_shared",      "train_mappo.py", ["--actor-mode", "shared",
                                             "--reward-mode", "local"]),
    ("VDN",               "train_vdn.py",   ["--mixer", "vdn"]),
    ("QMIX",              "train_vdn.py",   ["--mixer", "qmix"]),
    ("MAPPO_team",        "train_mappo.py", ["--actor-mode", "independent",
                                             "--reward-mode", "team"]),
    ("MAPPO_mixed",       "train_mappo.py", ["--actor-mode", "independent",
                                             "--reward-mode", "mixed"]),
    ("IA2C",              "train_sb3.py",   ["--algo", "A2C"]),
]


def build_cmd(name, script, extra, timesteps, patience):
    cmd = [sys.executable, "-u", script, "--timesteps", str(timesteps)]
    if script != "train_sb3.py":
        cmd += ["--patience", str(patience)]
    cmd += extra
    # train_sb3.py names its own output directory by algorithm
    if script != "train_sb3.py":
        cmd += ["--run-name", name]
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=150000)
    # Default patience of 8 stopped MAPPO_independent at update 100 of 292 and
    # left a policy that barely used its observations (2.6% extend, 1.6% flip
    # rate). Run to the full budget instead: the eval was still improving at
    # the last update, and the finished model beats always-switch on 5 of 8
    # metrics where the early-stopped one beat it on none.
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--only", default="",
                   help="comma-separated run names; default is all of them")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    wanted = [s.strip() for s in args.only.split(",") if s.strip()]
    runs = [r for r in RUNS if not wanted or r[0] in wanted]
    unknown = set(wanted) - {r[0] for r in RUNS}
    if unknown:
        raise SystemExit(f"unknown run name(s): {sorted(unknown)}")

    os.makedirs(LOG_DIR, exist_ok=True)
    print(f">> {len(runs)} training run(s), {args.timesteps} timesteps each, "
          f"one at a time")
    for i, (name, script, extra) in enumerate(runs, 1):
        print(f"   {i}. {name:<20} {' '.join(build_cmd(name, script, extra, args.timesteps, args.patience)[1:])}")
    if args.dry_run:
        return 0

    results, t_sweep = [], time.time()
    for i, (name, script, extra) in enumerate(runs, 1):
        cmd = build_cmd(name, script, extra, args.timesteps, args.patience)
        log_path = os.path.join(LOG_DIR, f"{name}.log")
        print(f"\n{'=' * 70}\n>> [{i}/{len(runs)}] {name}  ->  {log_path}\n"
              f">> {' '.join(cmd)}\n{'=' * 70}", flush=True)

        t0 = time.time()
        with open(log_path, "w", encoding="utf-8") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60.0

        results.append((name, rc, mins))
        status = "ok" if rc == 0 else f"FAILED (exit {rc})"
        print(f">> {name}: {status} in {mins:.0f} min", flush=True)
        if rc != 0:
            print(f">>   see {log_path} - continuing with the rest", flush=True)

    print(f"\n{'=' * 70}\nSWEEP DONE in {(time.time() - t_sweep) / 60:.0f} min")
    for name, rc, mins in results:
        print(f"  {name:<20} {'ok' if rc == 0 else f'FAILED ({rc})':<14} {mins:>6.0f} min")
    failed = [n for n, rc, _ in results if rc != 0]
    if failed:
        print(f"\n!! {len(failed)} run(s) failed: {', '.join(failed)}")
        print("!! Evaluate only the models that trained - evaluate_metrics.py "
              "picks up whatever is on disk, including a half-trained one.")
    print("\nNext: py -u evaluate_metrics.py --n-seeds 8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
