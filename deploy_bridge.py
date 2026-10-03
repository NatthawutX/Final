"""
The field bridge: everything the ten controllers are NOT.

It stands in for the physical world - the detectors buried in each approach and
the cabinet at each junction that actually drives the lamps. It owns the single
SUMO connection, and it serves each controller only that controller's own
readings. No agent process can see the network, which is what makes the
decentralisation claim checkable rather than asserted.

It also enforces the constraints a real cabinet enforces regardless of what the
policy asks for. sumo_env already implements the 10s minimum green and the 60s
forced switch, so those hold here unchanged: a controller that goes mad cannot
produce a two-second green.

Fallback: if a controller does not answer within the timeout, this sends "hold
the current green" on its behalf - action 0 in the cyclic action space, the
index of the phase already showing under phase selection (deploy_protocol.
hold_action). With the 60s forced switch that IS the fixed-time controller - the
same `Fixed-time` row measured across 8 seeds in results_metrics.csv (cyclic)
or results_phase.csv (phase). So the degraded mode is not a guess; its cost is
already published.

Mode A (default) is synchronous: the simulation does not advance until every
controller has answered or timed out. That keeps a run reproducible and
directly comparable with evaluate_metrics.py on the same seed. --realtime runs
the simulation on a wall clock instead, which is more lifelike and less
repeatable; use it to demonstrate, not to measure.

    py deploy_bridge.py --gui --route-idx 2 --seed 10001
    py deploy_bridge.py --no-dashboard --route-idx 0        # for experiments
"""
import argparse
import csv
import json
import os
import socket
import threading
import time

import numpy as np

import deploy_protocol as proto
from deploy_topology import load
from sumo_env import env_creator

SCENARIOS = ["morning", "midday", "evening"]


class AgentLink:
    """One connected controller."""

    def __init__(self, sock, addr):
        self.sock = sock
        self.addr = addr
        self.reader = proto.LineReader(sock)
        self.tls = None
        self.pid = None
        self.alive = True
        self.missed = 0

    def send(self, msg):
        try:
            self.sock.sendall(proto.encode(msg))
            return True
        except OSError:
            self.alive = False
            return False


class Bridge:
    def __init__(self, topo, args):
        self.topo = topo
        self.args = args
        self.links = {}                    # tls -> AgentLink
        self.lock = threading.Lock()
        self.action_mode = topo.get("action_mode", "cyclic")
        self.state = {
            "action_mode": self.action_mode,
            "running": False, "step": 0, "sim_time": 0.0,
            "scenario": SCENARIOS[args.route_idx], "seed": args.seed,
            "connected": 0, "expected": len(topo["nodes"]),
            "nodes": {t: {"status": "waiting", "pid": None, "phase": 0,
                          "queues": [], "total_queue": 0, "action": None,
                          "neighbor_status": {}, "decide_ms": None,
                          "fallbacks": 0, "decisions": 0}
                      for t in topo["nodes"]},
            "metrics": {"reward": 0.0, "delay_veh_h": 0.0,
                        "fixed_time_delay_veh_h": None, "total_queue": 0},
            "history": [],
        }
        self.state["metrics"]["fixed_time_delay_veh_h"] = self._baseline_delay()

    def _baseline_delay(self):
        """The measured fixed-time delay for exactly this scenario and seed.

        Taken from results_metrics.csv rather than re-simulated, so the
        reference line on the dashboard is the same number the thesis reports
        - and it is a real measurement of the fallback this bridge uses when a
        controller dies, not an illustration."""
        path = "results_phase.csv" if self.action_mode == "phase" else "results_metrics.csv"
        if not os.path.exists(path):
            return None
        want = (SCENARIOS[self.args.route_idx], str(self.args.seed))
        try:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    if (row["method"] == "Fixed-time"
                            and row["metric"] == "network_total_delay"
                            and (row["scenario"], row["seed"]) == want):
                        return float(row["value"]) / 3600.0
        except Exception:
            pass
        return None

    # ---------------- connection handling ----------------

    def serve(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # 127.0.0.1 only: binding a wildcard address triggers the Windows
        # firewall prompt, and nothing outside this machine should reach it.
        srv.bind(("127.0.0.1", self.topo["bridge_port"]))
        srv.listen(32)
        self.srv = srv
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while True:
            try:
                sock, addr = self.srv.accept()
            except OSError:
                return
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link = AgentLink(sock, addr)
            threading.Thread(target=self._handshake, args=(link,), daemon=True).start()

    def _handshake(self, link):
        try:
            msg = link.reader.read()
        except OSError:
            return
        if not msg or msg.get("type") != "hello":
            link.sock.close()
            return
        tls = msg["tls"]
        with self.lock:
            old = self.links.get(tls)
            if old is not None and old.alive:
                old.alive = False
                try:
                    old.sock.close()
                except OSError:
                    pass
            link.tls, link.pid = tls, msg["pid"]
            self.links[tls] = link
            self.state["nodes"][tls].update(status="ok", pid=msg["pid"])
            self.state["connected"] = sum(1 for l in self.links.values() if l.alive)
        print(f">> {tls} connected (pid {msg['pid']})")

    def wait_for_agents(self, expected, timeout):
        print(f">> waiting for {expected} controllers on 127.0.0.1:{self.topo['bridge_port']} ...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                n = sum(1 for l in self.links.values() if l.alive)
            if n >= expected:
                print(f">> all {n} controllers connected\n")
                return True
            time.sleep(0.2)
        with self.lock:
            n = sum(1 for l in self.links.values() if l.alive)
        print(f">> starting with {n}/{expected} controllers "
              f"(the rest run fixed-time)\n")
        return n > 0

    # ---------------- the decision cycle ----------------

    def gather(self, env, tls):
        conn = env.conn
        node = self.topo["nodes"][tls]
        queues = [conn.lane.getLastStepHaltingNumber(l) for l in node["lanes"]]
        ph = env.tls_phases[tls]
        return queues, ph["current_green_idx"], node["n_green"], ph["time_since_last_change"]

    def collect_actions(self, step, agents):
        """Ask every controller, wait for answers, fall back for the silent.

        A missing answer is not an error condition to abort on - it is the
        situation the whole design exists to survive, and it is handled the way
        a real installation handles it: that junction reverts to its fixed
        plan and the rest of the network carries on.
        """
        actions = {}
        pending = {}
        with self.lock:
            live = {t: l for t, l in self.links.items() if l.alive}

        for t in agents:
            link = live.get(t)
            if link is None:
                continue
            q, phase, n_green, since = self.pending_obs[t]
            if link.send(proto.observe_msg(step, t, q, phase, n_green, since,
                                           self.sim_time)):
                pending[t] = link

        deadline = time.time() + self.args.timeout
        for t, link in pending.items():
            remaining = max(0.01, deadline - time.time())
            link.sock.settimeout(remaining)
            try:
                msg = link.reader.read()
            except (OSError, ValueError):
                msg = None
            if msg and msg.get("type") == "action" and msg.get("step") == step:
                actions[t] = int(msg["action"])
                node = self.state["nodes"][t]
                node.update(action=actions[t],
                            neighbor_status=msg.get("neighbor_status", {}),
                            decide_ms=msg.get("decide_ms"),
                            probs=msg.get("probs"),
                            decisions=node["decisions"] + 1)
                degraded = [v for v in msg.get("neighbor_status", {}).values() if v != "ok"]
                node["status"] = "degraded" if degraded else "ok"
                link.missed = 0
            else:
                link.missed += 1
                if link.missed >= 2:
                    link.alive = False

        for t in agents:
            if t not in actions:
                # Fallback: hold the current green. With the 60s forced switch
                # this is exactly the measured Fixed-time controller. Under
                # phase selection "hold" is the current phase's index, NOT 0 -
                # 0 would make a dead junction jump to phase 0 every step.
                phase_now = self.pending_obs[t][1]
                actions[t] = proto.hold_action(self.action_mode, phase_now)
                node = self.state["nodes"][t]
                node.update(status="dead", action=actions[t], probs=None,
                            fallbacks=node["fallbacks"] + 1, neighbor_status={})
        return actions

    def run(self):
        topo = self.topo
        env_cfg = {
            "net_file": topo["net_file"],
            "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
            "sim_max_time": self.args.sim_time,
            "use_gui": self.args.gui,
            # the action space the controllers were trained in
            "action_mode": self.action_mode,
        }
        if self.args.tripinfo_out:
            # per-vehicle trip records, so a distributed run can be scored with
            # exactly the same traffic metrics as evaluate_metrics.py
            env_cfg["tripinfo_file"] = self.args.tripinfo_out
        env = env_creator(env_cfg)
        agents = list(env.possible_agents)

        obs_dict, _ = env.reset(seed=self.args.seed,
                                options={"route_idx": self.args.route_idx})
        self.sim_time = 0.0
        self.state["running"] = True
        step = 0
        cumulative_reward = 0.0
        delay_veh_s = 0.0
        t_start = time.time()

        try:
            while env.agents:
                self.pending_obs = {t: self.gather(env, t) for t in agents}

                total_q = 0
                for t in agents:
                    q, phase, _, since = self.pending_obs[t]
                    node = self.state["nodes"][t]
                    node.update(queues=q, phase=phase, total_queue=sum(q))
                    total_q += sum(q)

                actions = self.collect_actions(step, agents)
                obs_dict, rewards, terms, truncs, _ = env.step(actions)

                step += 1
                self.sim_time = env.sim_step
                cumulative_reward += float(np.mean(list(rewards.values())))
                # Live delay estimate: standing vehicles x the interval they
                # stood for. The reported figure comes from tripinfo at the end
                # of the episode; this is the running approximation the
                # monitoring view needs, and it is labelled as such.
                delay_veh_s += total_q * topo["decision_interval"]

                with self.lock:
                    self.state.update(step=step, sim_time=self.sim_time,
                                      connected=sum(1 for l in self.links.values() if l.alive))
                    self.state["metrics"].update(
                        reward=cumulative_reward,
                        delay_veh_h=delay_veh_s / 3600.0,
                        total_queue=total_q)
                    self.state["history"].append(
                        {"step": step, "sim_time": self.sim_time,
                         "delay_veh_h": delay_veh_s / 3600.0,
                         "reward": cumulative_reward, "queue": total_q,
                         "alive": sum(1 for n in self.state["nodes"].values()
                                      if n["status"] != "dead")})

                if step % 20 == 0:
                    dead = [t for t, n in self.state["nodes"].items() if n["status"] == "dead"]
                    print(f"step {step:>4} | sim {self.sim_time:>6.0f}s | queue {total_q:>4} | "
                          f"reward {cumulative_reward:>9.1f} | "
                          f"controllers {len(agents) - len(dead)}/{len(agents)}"
                          + (f" | fixed-time: {dead}" if dead else ""))

                if self.args.realtime:
                    target = t_start + self.sim_time / self.args.realtime
                    if target > time.time():
                        time.sleep(target - time.time())
        except KeyboardInterrupt:
            print("\n>> interrupted")
        finally:
            self.state["running"] = False
            elapsed = time.time() - t_start
            print(f"\n>> {step} decision steps in {elapsed:.0f}s wall clock")
            print(f">> cumulative reward       : {cumulative_reward:.1f}")
            print(f">> live delay estimate     : {delay_veh_s / 3600.0:.1f} veh-h")
            base = self.state['metrics']['fixed_time_delay_veh_h']
            if base:
                print(f">> fixed-time, same episode: {base:.1f} veh-h (measured, tripinfo)")
                print( ">>   note: not directly comparable - the live estimate counts "
                       "standing vehicles,\n>>   the measured figure comes from tripinfo. "
                       "Use evaluate_metrics.py to compare.")
            for t, n in self.state["nodes"].items():
                if n["fallbacks"]:
                    print(f">> {t}: {n['fallbacks']} steps on fixed-time fallback")
            for link in list(self.links.values()):
                link.send({"type": "shutdown"})
                try:
                    link.sock.close()
                except OSError:
                    pass
            env.close()
            if self.args.summary_out:
                with open(self.args.summary_out, "w") as f:
                    json.dump({"steps": step, "reward": cumulative_reward,
                               "delay_veh_h": delay_veh_s / 3600.0,
                               "scenario": SCENARIOS[self.args.route_idx],
                               "seed": self.args.seed,
                               "nodes": self.state["nodes"]}, f, indent=2)
                print(f">> summary written to {self.args.summary_out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--topology", default="deploy_topology.json")
    p.add_argument("--route-idx", type=int, default=2, choices=[0, 1, 2],
                   help="0 morning, 1 midday, 2 evening")
    p.add_argument("--seed", type=int, default=10001)
    p.add_argument("--sim-time", type=int, default=3600)
    p.add_argument("--timeout", type=float, default=2.0,
                   help="seconds to wait for a controller before falling back")
    p.add_argument("--wait-for", type=int, default=None,
                   help="controllers to wait for before starting (default: all)")
    p.add_argument("--wait-timeout", type=float, default=60.0)
    p.add_argument("--gui", action="store_true", help="show the SUMO window")
    p.add_argument("--realtime", type=float, default=0.0,
                   help="run at N x real time instead of as fast as possible; "
                        "0 = Mode A, reproducible")
    p.add_argument("--dashboard-port", type=int, default=8080)
    p.add_argument("--no-dashboard", action="store_true")
    p.add_argument("--summary-out", default=None)
    p.add_argument("--tripinfo-out", default=None,
                   help="write SUMO tripinfo for the episode, for traffic metrics")
    p.add_argument("--console", action="store_true",
                   help="operator console: runs are started, paced and steered from "
                        "the browser (console/), and the bridge stays up between runs. "
                        "Without this flag nothing below changes - experiments use the "
                        "default path")
    args = p.parse_args()

    topo = load(args.topology)
    print(f">> action_mode={topo.get('action_mode', 'cyclic')}")

    if args.console:
        from console.engine import ConsoleBridge
        from console.app import start_console
        bridge = ConsoleBridge(topo, args)
        bridge.serve()
        start_console(bridge, args.dashboard_port)
        print(f">> console: http://127.0.0.1:{args.dashboard_port}")
        expected = args.wait_for if args.wait_for is not None else len(topo["nodes"])
        bridge.wait_for_agents(expected, args.wait_timeout)
        bridge.run_forever()
        return

    bridge = Bridge(topo, args)
    bridge.serve()

    if not args.no_dashboard:
        from deploy_dashboard import start_dashboard
        start_dashboard(bridge, args.dashboard_port)
        print(f">> dashboard: http://127.0.0.1:{args.dashboard_port}")

    expected = args.wait_for if args.wait_for is not None else len(topo["nodes"])
    bridge.wait_for_agents(expected, args.wait_timeout)
    bridge.run()


if __name__ == "__main__":
    main()
