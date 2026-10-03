"""
Launch the whole distributed system: one bridge, ten controllers.

    py deploy_run.py --gui                          # watch it, with the dashboard
    py deploy_run.py --kill 257287343,J0            # start without two controllers
    py deploy_run.py --drop-rate 0.3                # every link loses 30% of messages
    py deploy_run.py --no-dashboard --summary-out run.json
    py deploy_run.py --console                      # operator console (console/)

Every controller is a real separate OS process with its own pid - check them in
Task Manager while it runs. Nothing here is a thread pretending to be a node.

deploy_run_all.ps1 does the same thing but gives each controller its own
console window, which is what to use in front of an audience.
"""
import argparse
import os
import subprocess
import sys
import time

from deploy_topology import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--topology", default="deploy_topology.json")
    p.add_argument("--route-idx", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--seed", type=int, default=10001)
    p.add_argument("--sim-time", type=int, default=3600)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--realtime", type=float, default=0.0)
    p.add_argument("--no-dashboard", action="store_true")
    p.add_argument("--dashboard-port", type=int, default=8080)
    p.add_argument("--summary-out", default=None)
    p.add_argument("--tripinfo-out", default=None)
    p.add_argument("--timeout", type=float, default=2.0)
    p.add_argument("--kill", default="",
                   help="comma-separated junctions to start WITHOUT, so the bridge "
                        "runs them on the fixed-time fallback from the first step")
    p.add_argument("--drop-rate", type=float, default=0.0)
    p.add_argument("--latency-ms", type=float, default=0.0)
    p.add_argument("--stale-limit", type=float, default=45.0)
    p.add_argument("--fail-after", type=int, default=0)
    p.add_argument("--quiet-agents", action="store_true", default=True)
    p.add_argument("--console", action="store_true",
                   help="operator console in the browser instead of one fixed run")
    args = p.parse_args()

    topo = load(args.topology)
    skip = {s.strip() for s in args.kill.split(",") if s.strip()}
    unknown = skip - set(topo["nodes"])
    if unknown:
        raise SystemExit(f"--kill names junctions that do not exist: {sorted(unknown)}")
    agents = [t for t in topo["agent_order"] if t not in skip]

    bridge_cmd = [sys.executable, "-u", "deploy_bridge.py",
                  "--topology", args.topology,
                  "--route-idx", str(args.route_idx),
                  "--seed", str(args.seed),
                  "--sim-time", str(args.sim_time),
                  "--timeout", str(args.timeout),
                  "--wait-for", str(len(agents)),
                  "--dashboard-port", str(args.dashboard_port)]
    if args.gui:
        bridge_cmd.append("--gui")
    if args.realtime:
        bridge_cmd += ["--realtime", str(args.realtime)]
    if args.no_dashboard:
        bridge_cmd.append("--no-dashboard")
    if args.summary_out:
        bridge_cmd += ["--summary-out", args.summary_out]
    if args.tripinfo_out:
        bridge_cmd += ["--tripinfo-out", args.tripinfo_out]
    if args.console:
        bridge_cmd.append("--console")

    print(f">> bridge: {len(agents)}/{len(topo['nodes'])} controllers will be started")
    if skip:
        print(f">> not started (fixed-time from step 0): {sorted(skip)}")

    bridge = subprocess.Popen(bridge_cmd)
    time.sleep(2.0)   # let the listening socket come up

    procs = []
    for tls in agents:
        cmd = [sys.executable, "-u", "deploy_agent.py", "--tls", tls,
               "--topology", args.topology,
               "--drop-rate", str(args.drop_rate),
               "--latency-ms", str(args.latency_ms),
               "--stale-limit", str(args.stale_limit)]
        if args.fail_after:
            cmd += ["--fail-after", str(args.fail_after)]
        if args.quiet_agents:
            cmd.append("--quiet")
        procs.append(subprocess.Popen(cmd))

    print(f">> {len(procs)} controller processes started: "
          f"pids {[p_.pid for p_ in procs]}")
    if args.console:
        print(f">> console: http://127.0.0.1:{args.dashboard_port}")
    elif not args.no_dashboard:
        print(f">> dashboard: http://127.0.0.1:{args.dashboard_port}")

    try:
        bridge.wait()
    except KeyboardInterrupt:
        print("\n>> stopping")
    finally:
        for p_ in procs:
            if p_.poll() is None:
                p_.terminate()
        if bridge.poll() is None:
            bridge.terminate()
        for p_ in procs:
            try:
                p_.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p_.kill()
    return bridge.returncode


if __name__ == "__main__":
    sys.exit(main() or 0)
