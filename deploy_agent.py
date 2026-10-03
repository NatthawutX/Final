"""
One intersection's controller, as a standalone process.

This is the deployable unit. It loads exactly one 77 KB file - its own
intersection's actor - and it has no way to reach any other intersection's
weights, the centralized critic, the training code, or sumo_env. Its entire
view of the world arrives over two sockets:

    TCP from the bridge   its own detectors and its own cabinet
    UDP from neighbours   three floats each, at most twice

Run one per intersection:

    py deploy_agent.py --tls 257288852
    py deploy_agent.py --tls 257287343 --drop-rate 0.3     # lossy link
    py deploy_agent.py --tls J0 --fail-after 40            # simulated failure

Failure handling is the interesting part, because the trained policy gives no
way to say "I do not know". The observation is 13 floats wide and a neighbour
that has gone quiet has to be written as SOMETHING; adding a validity flag
would make it 14 and the network could not accept it. Zeros read to the policy
as "that junction is empty and just changed phase", which is a confident wrong
answer rather than a missing one. So a stale report is preferred to a zeroed
one for a few cycles - a neighbour's queue changes slowly compared to the
45-second window - and only then does it fall back to zeros. Both policies are
measurable, which is what deploy_experiments.py does.
"""
import argparse
import json
import os
import random
import socket
import threading
import time

import numpy as np

import deploy_protocol as proto
from deploy_topology import load
from deploy_single_agent import SingleIntersectionController

# How long a neighbour's last report stays usable, in SIMULATED seconds.
# Three decision intervals. Beyond that the queue it describes has had time to
# change completely and the number is worse than no number.
STALE_LIMIT = 45.0


class NeighborListener:
    """Receives neighbour broadcasts on a background thread.

    Runs separately from the decision loop because UDP delivery is not
    synchronised with anything: a neighbour may broadcast before this process
    has even been told the current step exists. The socket buffer holds those
    until they are wanted.
    """

    def __init__(self, port, latency_ms=0.0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.latency_ms = latency_ms
        self.lock = threading.Lock()
        self.latest = {}          # tls -> (step, report, received_sim_time_unknown)
        self.running = True
        self.count = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            try:
                raw, _ = self.sock.recvfrom(4096)
            except OSError:
                return
            if self.latency_ms > 0:
                # Inbound delay stands in for a slow link. Applied on receive
                # rather than on send so one lagging node can be simulated
                # without touching its neighbours' processes.
                time.sleep(self.latency_ms / 1000.0)
            try:
                msg = proto.decode(raw)
            except Exception:
                continue
            if msg.get("type") != "state":
                continue
            with self.lock:
                self.latest[msg["tls"]] = msg
                self.count += 1

    def snapshot(self):
        with self.lock:
            return dict(self.latest)

    def close(self):
        self.running = False
        self.sock.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tls", required=True, help="which intersection this process controls")
    p.add_argument("--topology", default="deploy_topology.json")
    p.add_argument("--neighbor-wait", type=float, default=0.25,
                   help="seconds to wait for this step's neighbour reports before deciding")
    p.add_argument("--drop-rate", type=float, default=0.0,
                   help="probability of dropping each outgoing neighbour message")
    p.add_argument("--latency-ms", type=float, default=0.0,
                   help="artificial delay on incoming neighbour messages")
    p.add_argument("--stale-limit", type=float, default=STALE_LIMIT,
                   help="simulated seconds a neighbour report stays usable; "
                        "0 disables holding stale values (falls straight to zeros)")
    p.add_argument("--fail-after", type=int, default=0,
                   help="stop responding after N decisions, to demonstrate the "
                        "bridge's fallback without killing the process")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    topo = load(args.topology)
    if args.tls not in topo["nodes"]:
        raise SystemExit(f"{args.tls} is not in {args.topology}")
    node = topo["nodes"][args.tls]
    max_own, max_nbr = topo["max_own_lanes"], topo["max_neighbors"]

    action_mode = topo.get("action_mode", "cyclic")
    # n_green is this junction's own signal-program size - local configuration,
    # needed so a 3-phase junction can never select a 4th phase
    ctrl = SingleIntersectionController(node["model"], topo["obs_dim"],
                                        n_green=node["n_green"], action_mode=action_mode)
    n_params = sum(p_.numel() for p_ in ctrl.net.parameters())
    size_kb = os.path.getsize(node["model"]) / 1024.0

    listener = NeighborListener(node["udp_port"], latency_ms=args.latency_ms)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    neighbor_ports = {n: topo["nodes"][n]["udp_port"] for n in node["neighbors"]}

    sock = socket.create_connection((topo["bridge_host"], topo["bridge_port"]))
    reader = proto.LineReader(sock)
    sock.sendall(proto.encode(proto.hello_msg(args.tls, os.getpid(), node["udp_port"])))

    print(f">> {args.tls}: pid {os.getpid()}, model {os.path.basename(node['model'])} "
          f"({size_kb:.0f} KB, {n_params:,} params)")
    print(f">> {node['n_lanes']} lanes, {node['n_green']} green phases, "
          f"action_mode={action_mode}, "
          f"neighbours {node['neighbors'] or '(none - fully standalone)'}")
    if args.drop_rate or args.latency_ms:
        print(f">> degraded link: drop {args.drop_rate:.0%}, latency {args.latency_ms:.0f} ms")

    last_report = {}      # tls -> (report, sim_time it described)
    decisions = 0

    try:
        while True:
            msg = reader.read()
            if msg is None or msg.get("type") == "shutdown":
                break
            if msg.get("type") == "reset":
                # a new episode (operator console): simulated time restarts at
                # 0, so a report kept from the last run would look fresh
                last_report.clear()
                with listener.lock:
                    listener.latest.clear()
                continue
            if msg.get("type") != "observe":
                continue

            step, sim_time = msg["step"], msg["sim_time"]

            if args.fail_after and decisions >= args.fail_after:
                # Deliberately silent: the bridge must notice on its own and
                # fall the intersection back to fixed-time.
                continue

            t0 = time.perf_counter()

            # 1. tell the neighbours about myself - three floats
            avg_q = sum(msg["queues"]) / max(1, len(msg["queues"]))
            mine = proto.state_msg(step, args.tls, avg_q, msg["phase"],
                                   msg["n_green"], msg["time_since"])
            payload = proto.encode(mine)
            for n, port in neighbor_ports.items():
                if args.drop_rate and random.random() < args.drop_rate:
                    continue
                out.sendto(payload, ("127.0.0.1", port))

            # 2. wait briefly for THIS step's reports from my neighbours
            deadline = time.perf_counter() + args.neighbor_wait
            fresh = {}
            while time.perf_counter() < deadline and len(fresh) < len(node["neighbors"]):
                snap = listener.snapshot()
                for n in node["neighbors"]:
                    m = snap.get(n)
                    if m and m["step"] == step:
                        fresh[n] = m
                if len(fresh) == len(node["neighbors"]):
                    break
                time.sleep(0.005)

            # 3. resolve each neighbour slot: fresh > recent stale > zeros
            reports, status = {}, {}
            for n in node["neighbors"]:
                if n in fresh:
                    m = fresh[n]
                    r = proto.neighbor_features(m["avg_queue"], m["phase"],
                                                m["n_green"], m["time_since"])
                    last_report[n] = (r, sim_time)
                    reports[n] = r
                    status[n] = "ok"
                elif n in last_report and args.stale_limit > 0 \
                        and sim_time - last_report[n][1] <= args.stale_limit:
                    reports[n] = last_report[n][0]
                    status[n] = "stale"
                else:
                    status[n] = "lost"      # build_observation writes zeros

            # 4. build the observation and decide - the only 13 floats this
            #    process ever sees, all of them local
            own = proto.own_features(msg["queues"], msg["phase"], msg["n_green"],
                                     msg["time_since"], max_own)
            obs = np.array(proto.build_observation(own, reports, node["neighbors"],
                                                   max_own, max_nbr), dtype=np.float32)
            action, probs = ctrl.decide_with_probs(obs)
            decide_ms = (time.perf_counter() - t0) * 1000.0

            sock.sendall(proto.encode(
                proto.action_msg(step, args.tls, action, status, round(decide_ms, 2), probs)))
            decisions += 1

            if not args.quiet and decisions % 20 == 0:
                degraded = [k for k, v in status.items() if v != "ok"]
                shown = proto.describe_action(action_mode, action, msg["phase"])
                print(f"   step {step:>4}  {shown:<12} queues {msg['queues']}"
                      + (f"  neighbours {degraded}" if degraded else ""))
    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
        print(f">> {args.tls}: bridge closed the connection")
    except KeyboardInterrupt:
        pass
    finally:
        print(f">> {args.tls}: {decisions} decisions, "
              f"{listener.count} neighbour messages received")
        listener.close()
        out.close()
        sock.close()


if __name__ == "__main__":
    main()
