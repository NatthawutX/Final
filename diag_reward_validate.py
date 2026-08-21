"""Does the new reward agree with the traffic-engineering metrics we trust?

A reward is only worth optimizing if ranking controllers by it matches ranking
them by independent measures of good traffic control. Phase G (evaluate_metrics.py)
gives us those measures. This scores the three reference controllers under the
NEW reward and prints them next to the Phase G numbers for the same controllers.
"""
import numpy as np
import torch

from sumo_env import env_creator
from compare_algorithms import (make_fixed_time_predict_fn,
                                make_always_switch_predict_fn,
                                make_mappo_predict_fn)

env = env_creator({"net_file": "map.net.xml",
                   "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
                   "sim_max_time": 3600})

CTRL = {
    "Fixed-time (60s)": make_fixed_time_predict_fn(env),
    "Always-switch (15s)": make_always_switch_predict_fn(env),
    "MAPPO_fixed (old reward)": make_mappo_predict_fn(
        "models_mappo/MAPPO_fixed/best_actor.pt", env, torch.device("cpu")),
}

# from run_logs/phase_g_final.log, overall columns
PHASE_G = {
    "Fixed-time (60s)":         (578.3, 7.0),
    "Always-switch (15s)":      (525.1, 9.2),
    "MAPPO_fixed (old reward)": (559.6, 6.6),
}

rows = {}
for name, fn in CTRL.items():
    per_scen = []
    for ridx in range(3):
        obs, _ = env.reset(seed=10001, options={"route_idx": ridx})
        tot = 0.0
        while env.agents:
            obs, rew, te, tr, _ = env.step(fn(obs))
            tot += float(np.mean(list(rew.values())))
        per_scen.append(tot)
    rows[name] = float(np.mean(per_scen))
env.close()

print("\n" + "=" * 78)
print("NEW reward vs. the Phase G metrics it is supposed to reflect")
print("=" * 78)
print(f"{'controller':<26}{'new reward':>13}{'total delay':>14}{'corridor stops':>16}")
print("-" * 78)
for name, r in sorted(rows.items(), key=lambda kv: -kv[1]):
    d, s = PHASE_G[name]
    print(f"{name:<26}{r:>13.1f}{d:>14.1f}{s:>16.1f}")
print("=" * 78)
print("new reward: higher is better | delay & stops: lower is better")
