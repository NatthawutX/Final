"""
Fair head-to-head comparison between a trained IPPO model (train_sb3.py) and
a trained MAPPO model (train_mappo.py), using the IDENTICAL evaluation
protocol for both: N deterministic episodes per scenario (morning/midday/
evening), one per fixed SUMO seed, scored on the raw local reward.

Why this exists: each pipeline's own internal "best model" checkpointing
uses a noisy single-random-scenario eval (SB3's EvalCallback for IPPO,
train_mappo.py's run_full_eval for MAPPO). Comparing two numbers each picked
out by a different noisy criterion isn't a fair fight.

Why N seeds per scenario, not 1: fixing route_idx alone is NOT enough for a
deterministic episode - sumo_env.py's reset() also draws a random SUMO
simulation seed (traffic microsimulation randomness: gap acceptance, driver
sigma, etc.) from the env's own RNG. Left unfixed, this alone was observed to
swing the SAME frozen model's score on the SAME scenario by ~3800 points
(about 47%) between two runs. Every method here is evaluated on the exact
same fixed list of SUMO seeds per scenario, so remaining variance is a fair,
shared measuring stick rather than lottery noise favoring whichever method
happened to be evaluated with easier traffic.

Usage:
    python compare_algorithms.py --ippo-algo PPO --mappo-reward-mode local --n-seeds 5
"""
import argparse
import os

import numpy as np
import torch

from sumo_env import env_creator
from mappo_model import agent_onehot_matrix, load_actor

# Fixed base seeds - same across every method/run of this script, so all
# methods are judged against identical traffic randomness per scenario.
BASE_SEEDS = [10001, 10002, 10003, 10004, 10005, 10006, 10007, 10008]


def run_episode_local_reward(eval_env, predict_fn, agents, route_idx, seed):
    """One fully deterministic episode: fixed scenario AND fixed SUMO seed."""
    obs_dict, _ = eval_env.reset(seed=seed, options={"route_idx": route_idx})
    total = 0.0
    while eval_env.agents:
        actions = predict_fn(obs_dict)
        obs_dict, rewards, terms, truncs, infos = eval_env.step(actions)
        total += float(np.mean(list(rewards.values())))
    return total


def eval_all_scenarios(eval_env, predict_fn, agents, n_seeds):
    """Returns {scenario_idx: [score_per_seed, ...]} using the same BASE_SEEDS
    (truncated/extended to n_seeds) for every scenario."""
    seeds = BASE_SEEDS[:n_seeds]
    return {
        i: [run_episode_local_reward(eval_env, predict_fn, agents, route_idx=i, seed=s) for s in seeds]
        for i in range(len(eval_env.route_files))
    }


# ---------------------------------------------------------------------------
# Policy loaders. Factored out so evaluate_metrics.py (Phase G) drives the
# exact same policies through a different measuring stick, with no second
# copy of the loading logic to drift out of sync.
# ---------------------------------------------------------------------------

def make_mappo_predict_fn(actor_path, eval_env, device):
    agents = eval_env.possible_agents
    n_agents = len(agents)
    # handles both the shared and the per-intersection (independent) layouts
    actor = load_actor(actor_path, eval_env.max_obs_dim, n_agents, device=device)
    agent_ids = agent_onehot_matrix(n_agents, device=device)

    def predict_fn(obs_dict):
        obs_arr = np.stack([obs_dict[a] for a in agents], axis=0)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
        with torch.no_grad():
            actions_t, _ = actor.act(obs_t, agent_ids, deterministic=True)
        actions_np = actions_t.cpu().numpy()
        return {agents[j]: int(actions_np[j]) for j in range(n_agents)}

    return predict_fn


def make_sb3_predict_fn(model_path, algo, eval_env):
    from stable_baselines3 import PPO, DQN, A2C
    from sb3_contrib import QRDQN

    loaders = {"PPO": PPO, "DQN": DQN, "A2C": A2C, "QRDQN": QRDQN}
    model = loaders[algo].load(model_path)
    agents = eval_env.possible_agents

    def predict_fn(obs_dict):
        # Parameter-shared policy: predict each agent's action from its own
        # local observation directly, bypassing the SuperSuit vec-env wrapper
        # used at training time (harmless here - obs are already uniform-size
        # per agent post-refactor, so SuperSuit's padding was a no-op anyway).
        actions = {}
        for a in agents:
            action, _ = model.predict(obs_dict[a], deterministic=True)
            actions[a] = int(action)
        return actions

    return predict_fn


def make_fixed_time_predict_fn(eval_env):
    """No RL, action 0 everywhere = "extend current green". The env's max_green
    safety net still forces a switch at 60s, so this is effectively a 60s
    fixed-cycle controller."""
    agents = eval_env.possible_agents
    return lambda obs_dict: {a: 0 for a in agents}


def make_always_switch_predict_fn(eval_env):
    """No RL, action 1 everywhere = advance a phase at every decision point,
    i.e. a fixed 15s (decision_interval) cycle.

    This is not a strawman - it is the control condition. A trained A2C policy
    was measured emitting action 1 on 100% of decisions with 0% sensitivity to
    its observations, meaning it had collapsed onto exactly this controller.
    Any learned policy that cannot beat this row has not learned to use traffic
    state, however good its reward looks."""
    agents = eval_env.possible_agents
    return lambda obs_dict: {a: 1 for a in agents}


def eval_mappo(actor_path, env_config, device, n_seeds):
    eval_env = env_creator(env_config)
    predict_fn = make_mappo_predict_fn(actor_path, eval_env, device)
    results = eval_all_scenarios(eval_env, predict_fn, eval_env.possible_agents, n_seeds)
    eval_env.close()
    return results


def eval_sb3(model_path, algo, env_config, n_seeds):
    eval_env = env_creator(env_config)
    predict_fn = make_sb3_predict_fn(model_path, algo, eval_env)
    results = eval_all_scenarios(eval_env, predict_fn, eval_env.possible_agents, n_seeds)
    eval_env.close()
    return results


def eval_fixed_time_baseline(env_config, n_seeds):
    eval_env = env_creator(env_config)
    predict_fn = make_fixed_time_predict_fn(eval_env)
    results = eval_all_scenarios(eval_env, predict_fn, eval_env.possible_agents, n_seeds)
    eval_env.close()
    return results


def eval_always_switch_baseline(env_config, n_seeds):
    eval_env = env_creator(env_config)
    predict_fn = make_always_switch_predict_fn(eval_env)
    results = eval_all_scenarios(eval_env, predict_fn, eval_env.possible_agents, n_seeds)
    eval_env.close()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ippo-algo", type=str, default="PPO", choices=["PPO", "DQN", "A2C", "QRDQN"])
    parser.add_argument("--mappo-reward-mode", type=str, default="local", choices=["local", "team", "mixed"],
                         help="Ignored if --mappo-run-names is given.")
    parser.add_argument("--mappo-run-names", type=str, default=None,
                         help="Comma-separated models_mappo/<name> directories to evaluate and compare "
                              "(e.g. 'MAPPO,MAPPO_lowent'). Overrides --mappo-reward-mode.")
    parser.add_argument("--n-seeds", type=int, default=5, help="SUMO seeds per scenario (max 8, shared across all methods)")
    parser.add_argument("--skip-ippo", action="store_true")
    parser.add_argument("--skip-mappo", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    n_seeds = min(args.n_seeds, len(BASE_SEEDS))

    env_config = {
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "sim_max_time": 3600,
    }
    scenario_names = ["morning", "midday", "evening"]
    device = torch.device("cpu")

    results = {}

    if not args.skip_baseline:
        print(f">> Evaluating fixed-time baseline (no RL, 60s cycle), {n_seeds} seeds/scenario...")
        results["Fixed-time (60s)"] = eval_fixed_time_baseline(env_config, n_seeds)
        print(f">> Evaluating always-switch control (no RL, 15s cycle), {n_seeds} seeds/scenario...")
        results["Always-switch (15s)"] = eval_always_switch_baseline(env_config, n_seeds)

    if not args.skip_ippo:
        ippo_dir = f"models_sb3/{args.ippo_algo}"
        ippo_path = os.path.join(ippo_dir, "best_model.zip")
        if not os.path.exists(ippo_path):
            ippo_path = os.path.join(ippo_dir, f"{args.ippo_algo}_final.zip")
        if os.path.exists(ippo_path):
            print(f">> Evaluating IPPO ({args.ippo_algo}) from '{ippo_path}', {n_seeds} seeds/scenario...")
            results[f"IPPO ({args.ippo_algo})"] = eval_sb3(ippo_path, args.ippo_algo, env_config, n_seeds)
        else:
            print(f">> Skipping IPPO: no model found under '{ippo_dir}'")

    if not args.skip_mappo:
        if args.mappo_run_names:
            mappo_dirs = [name.strip() for name in args.mappo_run_names.split(",")]
        else:
            mappo_dirs = ["MAPPO" if args.mappo_reward_mode == "local" else f"MAPPO_{args.mappo_reward_mode}"]

        for algo_dir in mappo_dirs:
            mappo_dir = f"models_mappo/{algo_dir}"
            mappo_path = os.path.join(mappo_dir, "best_actor.pt")
            if not os.path.exists(mappo_path):
                mappo_path = os.path.join(mappo_dir, "mappo_actor_final.pt")
            label = "MAPPO" if len(mappo_dirs) == 1 else f"MAPPO ({algo_dir})"
            if os.path.exists(mappo_path):
                print(f">> Evaluating {label} from '{mappo_path}', {n_seeds} seeds/scenario...")
                results[label] = eval_mappo(mappo_path, env_config, device, n_seeds)
            else:
                print(f">> Skipping {label}: no model found under '{mappo_dir}'")

    print("\n" + "=" * 96)
    header = f"{'Method':<22}" + "".join(f"{s:>16}" for s in scenario_names) + f"{'overall':>18}"
    print(header)
    print("-" * 96)
    for name, per_scenario in results.items():
        all_scores = []
        row = f"{name:<22}"
        for i in range(len(scenario_names)):
            scores = per_scenario[i]
            all_scores.extend(scores)
            row += f"{np.mean(scores):>10.1f}+/-{np.std(scores):<5.0f}"
        row += f"{np.mean(all_scores):>12.1f}+/-{np.std(all_scores):<5.0f}"
        print(row)
    print("=" * 96)
    print(f"(higher / less negative = better; local reward, {n_seeds} fixed SUMO seeds per scenario, mean+/-std)")


if __name__ == "__main__":
    main()
