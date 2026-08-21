"""Which term actually drives the reward?

Three of four SB3 algorithms collapse onto a constant "switch every 15s" action.
The suspicion is that the reward's shape, not the algorithms, causes it: the only
term that can be positive (the Presslight delta) is a DIFFERENCE in waiting time,
so summed over an episode it telescopes to roughly zero, while every other term is
a non-negative penalty accumulated at every step. If so, the episode return is
essentially "minus the accumulated penalties", and whichever penalty is largest
defines the objective the agent really optimizes.

Prints, per controller, the episode-summed contribution of each term (already
scaled by its coefficient and the /100, so the numbers add up to the score).
"""
import numpy as np

from sumo_env import SumoMultiAgentEnv, env_creator

ENV_CONFIG = {
    "net_file": "map.net.xml",
    "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
    "sim_max_time": 3600,
}


class InstrumentedEnv(SumoMultiAgentEnv):
    """Records each reward term. Recomputes them independently and cross-checks
    against the real _compute_local_reward so the breakdown cannot silently
    drift from the reward actually used."""

    def reset_terms(self):
        self.terms = {k: 0.0 for k in
                      ("base", "queue", "starvation", "pressure", "teleport", "total")}
        self.cand = {k: 0.0 for k in
                     ("abs_waiting", "worst_avg_wait", "queue_raw", "pressure_raw", "switches")}
        self.max_mismatch = 0.0

    def _compute_local_reward(self, agent):
        current_waiting = 0.0
        max_lane_waiting = 0.0
        for lane in self.tls_lanes[agent]:
            lw = self.conn.lane.getWaitingTime(lane)
            current_waiting += lw
            max_lane_waiting = max(max_lane_waiting, lw)

        base = self.last_measure[agent]["total_waiting"] - current_waiting
        queue = sum(self.conn.lane.getLastStepHaltingNumber(l) for l in self.tls_lanes[agent])
        starvation = (max_lane_waiting / 50.0) ** 2
        inc = sum(self.conn.lane.getLastStepVehicleNumber(l) for l in self.tls_lanes[agent])
        out = sum(self.conn.lane.getLastStepVehicleNumber(l)
                  for l in self.tls_outgoing_lanes.get(agent, []))
        pressure = max(0, inc - out)
        teleport = 50.0 * self.step_teleports if (self.step_teleports > 0 and max_lane_waiting > 200) else 0.0

        # contributions as they land in the final score
        self.terms["base"] += base / 100.0
        self.terms["queue"] += -(0.5 * queue) / 100.0
        self.terms["starvation"] += -starvation / 100.0
        self.terms["pressure"] += -(0.3 * pressure) / 100.0
        self.terms["teleport"] += -teleport / 100.0

        # --- candidate replacement terms, measured but not used ---
        veh_counts = [self.conn.lane.getLastStepVehicleNumber(l) for l in self.tls_lanes[agent]]
        lane_waits = [self.conn.lane.getWaitingTime(l) for l in self.tls_lanes[agent]]
        # per-vehicle average wait on the worst-served lane (what the
        # starvation comment intended; lane.getWaitingTime is a SUM over
        # vehicles, not a per-vehicle figure)
        worst_avg = max((w / max(1, c) for w, c in zip(lane_waits, veh_counts)), default=0.0)
        self.cand["abs_waiting"] += current_waiting
        self.cand["worst_avg_wait"] += worst_avg
        self.cand["queue_raw"] += queue
        self.cand["pressure_raw"] += pressure
        ph = self.tls_phases[agent]
        if ph["time_since_last_change"] == 0:
            self.cand["switches"] += 1

        real = super()._compute_local_reward(agent)   # also updates last_measure
        mine = (base - 0.5 * queue - starvation - 0.3 * pressure - teleport) / 100.0
        self.max_mismatch = max(self.max_mismatch, abs(real - mine))
        self.terms["total"] += real
        return real


def run(env, predict_fn, route_idx=0, seed=10001):
    env.reset_terms()
    obs, _ = env.reset(seed=seed, options={"route_idx": route_idx})
    n = len(env.possible_agents)
    while env.agents:
        obs, rew, te, tr, _ = env.step(predict_fn(obs, env.possible_agents))
    return ({k: v / n for k, v in env.terms.items()},
            {k: v / n for k, v in env.cand.items()},
            env.max_mismatch)


CONTROLLERS = {
    "Fixed-time (60s)": lambda obs, agents: {a: 0 for a in agents},
    "Always-switch (15s)": lambda obs, agents: {a: 1 for a in agents},
}


def main():
    env = InstrumentedEnv(**ENV_CONFIG)

    rows, cands = {}, {}
    for name, fn in CONTROLLERS.items():
        rows[name], cands[name], mism = run(env, fn)
        print(f"  ({name}: max term-vs-reward mismatch {mism:.2e})")

    try:
        import torch
        from compare_algorithms import make_mappo_predict_fn
        pf = make_mappo_predict_fn("models_mappo/MAPPO_fixed/best_actor.pt", env, torch.device("cpu"))
        rows["MAPPO_fixed"], cands["MAPPO_fixed"], mism = run(env, lambda obs, agents: pf(obs))
        print(f"  (MAPPO_fixed: max term-vs-reward mismatch {mism:.2e})")
    except Exception as e:
        print(f"  (skipping MAPPO: {e})")

    env.close()

    keys = ["base", "queue", "starvation", "pressure", "teleport", "total"]
    print("\n" + "=" * 88)
    print("Episode-summed reward contribution per agent (morning, seed 10001)")
    print("=" * 88)
    print(f"{'controller':<22}" + "".join(f"{k:>11}" for k in keys))
    print("-" * 88)
    for name, t in rows.items():
        print(f"{name:<22}" + "".join(f"{t[k]:>11.1f}" for k in keys))
    print("=" * 88)
    ckeys = ["abs_waiting", "worst_avg_wait", "queue_raw", "pressure_raw", "switches"]
    print("\nRaw (unscaled) magnitudes of candidate terms, episode-summed per agent")
    print("-" * 88)
    print(f"{'controller':<22}" + "".join(f"{k:>16}" for k in ckeys))
    for name, c in cands.items():
        print(f"{name:<22}" + "".join(f"{c[k]:>16.1f}" for k in ckeys))
    print("-" * 88)
    print("switches = phase changes per agent over the 240-step episode")
    print("")
    print("base = Presslight delta (the only term that can be positive)")
    print("all others are penalties, accumulated every one of the 240 steps")


if __name__ == "__main__":
    main()
