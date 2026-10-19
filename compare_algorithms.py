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
    # Junctions differ in how many green phases they have, so the surplus
    # actions at the smaller ones must be masked here too - not only during
    # training - or a deterministic argmax can pick a phase that junction does
    # not have. In cyclic mode the mask is all-ones and changes nothing.
    expected = eval_env.action_spaces[agents[0]].n
    got = getattr(actor, "act_dim", None) or getattr(actor, "out_dim", None)
    if got != expected:
        raise SystemExit(
            f"{actor_path} has {got} actions but the env's action_mode="
            f"{eval_env.action_mode!r} needs {expected}. A checkpoint can only "
            f"be evaluated in the action space it was trained in.")
    actor.set_action_mask(eval_env.action_mask_matrix())
    actor = actor.to(device)
    agent_ids = agent_onehot_matrix(n_agents, device=device)

    def predict_fn(obs_dict):
        obs_arr = np.stack([obs_dict[a] for a in agents], axis=0)
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
        with torch.no_grad():
            actions_t, _ = actor.act(obs_t, agent_ids, deterministic=True)
        actions_np = actions_t.cpu().numpy()
        return {agents[j]: int(actions_np[j]) for j in range(n_agents)}

    return predict_fn


def make_ma2c_predict_fn_from_model(model, fp, eval_env, device):
    """MA2C is recurrent and reads its neighbours' previous policies, so unlike
    every other predict_fn this one carries state between calls: the LSTM state
    and the last policy of every junction. Both are cleared when the env is at
    the first decision of an episode (sim_step == 0 right after reset()), which
    is what the authors' `done = True` before the first forward does.
    Deterministic: argmax of the masked softmax, as for every other model."""
    from ma2c_model import FingerprintObs  # noqa: F401  (fp is built by the caller)
    agents = eval_env.possible_agents
    mem = {}

    def predict_fn(obs_dict):
        if eval_env.sim_step == 0 or not mem:
            mem["state"] = model.init_state(1)
            mem["pi"] = fp.uniform.copy()
            mem["done"] = torch.ones(1, device=device)
        obs13 = np.stack([obs_dict[a] for a in agents], axis=0)
        x = torch.as_tensor(fp.build(obs13, mem["pi"]), device=device).unsqueeze(1)
        probs, _, mem["state"] = model.step(x, mem["done"], mem["state"])
        mem["done"] = torch.zeros(1, device=device)
        p = probs[:, 0].cpu().numpy()
        mem["pi"] = p
        acts = p.argmax(axis=1)
        np.add.at(predict_fn.action_counts, acts, 1)
        return {agents[j]: int(acts[j]) for j in range(len(agents))}

    predict_fn.action_counts = np.zeros(fp.n_a, dtype=np.int64)
    return predict_fn


def make_ma2c_predict_fn(model_path, eval_env, device):
    from ma2c_model import load_ma2c, FingerprintObs
    model, ck = load_ma2c(model_path, device=device)
    expected = eval_env.action_spaces[eval_env.possible_agents[0]].n
    if model.n_a != expected:
        raise SystemExit(f"{model_path} has {model.n_a} actions but the env needs {expected}")
    model.set_action_mask(eval_env.action_mask_matrix())
    model.eval()
    fp = FingerprintObs(eval_env, ck["coop_gamma"])
    return make_ma2c_predict_fn_from_model(model, fp, eval_env, device)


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


def _to_action(eval_env, info, target_idx):
    """Express "show green phase target_idx next" in whichever action space the
    env is running.

    Every non-RL controller below decides on a target phase and then calls this,
    so the same controller code runs under both action spaces and the cyclic
    versus acyclic comparison is a comparison of the action space rather than of
    two separate implementations. Under "cyclic" a controller can only extend or
    step to the next phase, so a target further round the cycle becomes "advance
    towards it"; under "phase" it is shown directly.
    """
    cur = info['current_green_idx']
    if eval_env.action_mode == "cyclic":
        return 0 if target_idx == cur else 1
    return target_idx


def make_fixed_time_predict_fn(eval_env):
    """No RL, hold the current green. The env's max_green safety net still
    forces a switch at 60s, so this is effectively a 60s fixed-cycle
    controller."""
    agents = eval_env.possible_agents
    return lambda obs_dict: {
        a: _to_action(eval_env, eval_env.tls_phases[a],
                      eval_env.tls_phases[a]['current_green_idx'])
        for a in agents}


def make_always_switch_predict_fn(eval_env):
    """No RL, advance a phase at every decision point, i.e. a fixed 15s
    (decision_interval) cycle.

    This is not a strawman - it is the control condition. A trained A2C policy
    was measured emitting action 1 on 100% of decisions with 0% sensitivity to
    its observations, meaning it had collapsed onto exactly this controller.
    Any learned policy that cannot beat this row has not learned to use traffic
    state, however good its reward looks."""
    agents = eval_env.possible_agents

    def predict(obs_dict):
        actions = {}
        for a in agents:
            info = eval_env.tls_phases[a]
            nxt = (info['current_green_idx'] + 1) % len(info['green_indices'])
            actions[a] = _to_action(eval_env, info, nxt)
        return actions

    return predict


# ---------------------------------------------------------------------------
# Reference controllers from the traffic-signal-control literature.
#
# Both are the formulations implemented in LibSignal (Mei et al., Machine
# Learning, 2023), the cross-simulator benchmark library, rather than each
# method's original paper - because those are the versions every recent RL
# paper compares against, so this table is comparable to the literature.
#
# Both read the simulator directly instead of the 13-float observation, the
# same way the two no-RL rows above ignore it. The observation was designed
# for the policies; holding a reference controller to it would handicap it
# with a limitation that is ours, not the method's.
#
# Neither is tuned. Parameters are LibSignal's defaults (t_min=10). Tuning a
# baseline on the reporting seeds is exactly the "did you tune theirs as hard
# as yours?" objection that makes a comparison worthless - and BASE_SEEDS is
# the test set, so any tuning would have to happen on EVAL_SEEDS instead.
# ---------------------------------------------------------------------------

def _lane_counts(conn, lanes, halting=False):
    """One traci call per UNIQUE lane, not one per movement.

    The pressure of a phase sums over movements, and several movements share an
    approach lane, so the naive version queries the same lane up to four times
    per decision.
    """
    get = (conn.lane.getLastStepHaltingNumber if halting
           else conn.lane.getLastStepVehicleNumber)
    return {ln: get(ln) for ln in lanes}


def make_maxpressure_predict_fn(eval_env, t_min=10):
    """Max-pressure control, cyclic-phase variant.

    pressure(phase) = sum over the movements that phase serves of
                      (vehicles on the incoming lane - vehicles on the outgoing
                      lane)

    This is the count-based formulation from PressLight (Wei et al., KDD 2019)
    and LibSignal, NOT Varaiya's original (2013). Varaiya weights each movement
    by its saturation rate and compares against the turn-ratio-weighted AVERAGE
    of the downstream queues; his stability proof is stated for that version, so
    nothing here inherits it. The simplified form is used because it is what the
    RL literature benchmarks against, and because turning ratios were only
    measured in the field at 2 of these 10 junctions - the rest would have to be
    invented, and a baseline standing on invented numbers is worth nothing.

    Max pressure is natively ACYCLIC - it shows whichever phase has the highest
    pressure right now. Under action_mode="cyclic" the action space cannot
    express that, so it degrades to the cyclic variant of "Max-pressure signal
    control with cyclical phase structure", Transportation Research Part C
    (2020): extend while the current phase is the arg-max, otherwise advance,
    walking round the cycle towards it. Under action_mode="phase" it jumps
    straight to the arg-max and is the published algorithm. The difference
    between the two rows is therefore a measurement of what the action space
    costs, and the "phase" row is the one comparable to the literature.
    """
    agents = eval_env.possible_agents
    phase_links = {a: eval_env.tls_phase_links[a] for a in agents}
    # every lane any pressure term needs, deduplicated across all agents
    lanes = sorted({ln for a in agents for mv in phase_links[a].values()
                    for pair in mv for ln in pair})

    def predict(obs_dict):
        conn = eval_env.conn
        count = _lane_counts(conn, lanes)
        actions = {}
        for a in agents:
            info = eval_env.tls_phases[a]
            greens = info['green_indices']
            if info['time_since_last_change'] < t_min:
                actions[a] = _to_action(eval_env, info,
                                        info['current_green_idx'])  # min green
                continue
            pressures = [sum(count[i] - count[o] for i, o in phase_links[a][g])
                         for g in greens]
            best = max(range(len(greens)), key=lambda k: pressures[k])
            actions[a] = _to_action(eval_env, info, best)
        return actions

    return predict


def make_sotl_predict_fn(eval_env, t_min=10, min_green_vehicle=1,
                         max_red_vehicle=6):
    """Self-Organizing Traffic Lights, in LibSignal's formulation.

    Hold the current phase unless the minimum green has been served AND either
      * the green approaches have run dry (<= min_green_vehicle waiting) while
        the red approaches have backed up (> max_red_vehicle waiting), or
      * nobody at all is waiting on green while somebody is waiting on red.

    SOTL is cyclic BY DEFINITION - LibSignal advances it with
    (current_phase + 1) % n_phases - so unlike max pressure it is unchanged
    between the two action modes, and nothing about the method had to be
    adapted to either. That makes it a useful control on the cyclic/acyclic
    comparison: if every row moves when the action space changes, something
    other than the action space moved too.

    Counts are HALTING vehicles (SUMO's getLastStepHaltingNumber), matching
    LibSignal's lane_waiting_count.
    """
    agents = eval_env.possible_agents
    phase_links = {a: eval_env.tls_phase_links[a] for a in agents}
    # incoming approaches only - SOTL counts who is waiting, not where they go
    in_lanes = {a: sorted(eval_env.tls_lanes[a]) for a in agents}
    lanes = sorted({ln for a in agents for ln in in_lanes[a]})

    def predict(obs_dict):
        conn = eval_env.conn
        wait = _lane_counts(conn, lanes, halting=True)
        actions = {}
        for a in agents:
            info = eval_env.tls_phases[a]
            if info['time_since_last_change'] < t_min:
                actions[a] = _to_action(eval_env, info, info['current_green_idx'])
                continue
            cur_green = info['green_indices'][info['current_green_idx']]
            green_lanes = {i for i, _ in phase_links[a][cur_green]}
            n_green = sum(wait[ln] for ln in green_lanes if ln in wait)
            n_red = sum(wait[ln] for ln in in_lanes[a]) - n_green
            switch = ((n_green <= min_green_vehicle and n_red > max_red_vehicle)
                      or (n_green == 0 and n_red > 0))
            cur_idx = info['current_green_idx']
            nxt = (cur_idx + 1) % len(info['green_indices'])
            actions[a] = _to_action(eval_env, info, nxt if switch else cur_idx)
        return actions

    return predict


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


def eval_reference_controller(env_config, n_seeds, factory):
    """Shared by the two literature controllers - they differ only in factory."""
    eval_env = env_creator(env_config)
    predict_fn = factory(eval_env)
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
        print(f">> Evaluating Max Pressure (no RL, literature), {n_seeds} seeds/scenario...")
        results["MaxPressure"] = eval_reference_controller(
            env_config, n_seeds, make_maxpressure_predict_fn)
        print(f">> Evaluating SOTL (no RL, literature), {n_seeds} seeds/scenario...")
        results["SOTL"] = eval_reference_controller(
            env_config, n_seeds, make_sotl_predict_fn)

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
