"""
MA2C (Chu et al., IEEE T-ITS 2020) as a literature baseline, on THIS env.

The algorithm follows the authors' code (deeprl_signal_control, ma2c agent,
config_ma2c_real.ini - their real-network config, the closest to ours); see
ma2c_model.py for the network. What stays this project's, on purpose, so the
comparison measures the algorithm and nothing else:
  - the env: 13-float observation, phase action space with mask, reward v1
    local, 15 s decisions, 5 s yellow (sumo_env is not modified);
  - the training budget (300k decision-steps, as every main-set model) and
    checkpoint selection on the held-out EVAL_SEEDS, scored on the raw local
    reward exactly like train_mappo.py / train_vdn.py.

Authors' settings used unchanged: RMSprop (alpha 0.99, eps 1e-5), lr 5e-4
constant, gamma 0.99, n-step 40 (batch_size), entropy 0.01 constant, value 0.5,
grad clip 40, coop_gamma 0.9, reward clip 2. reward_norm: the authors divide
by an env-specific constant chosen from "typical values in sim" (20 on their
real network, whose reward is a vehicle count); our reward v1 is already O(1)
after their per-neighbourhood averaging (mean |r| 0.72 under always-switch on
non-eval seeds), so the constant is 1.

Speed-only change: 4 SUMO instances collect in parallel, and each instance's
40-step segment is applied as its OWN update, in turn - so every update is the
authors' 40-transition A2C update, and the number of updates per transition is
theirs; the only difference from one instance is that segments 2-4 of a round
were collected with the weights from before segments 1-3 were applied.

    py -u train_ma2c.py --timesteps 300000 --run-name MA2C_phase_300k_fix
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from sumo_env import env_creator
from ma2c_model import MA2CAgents, TF1RMSprop, FingerprintObs, save_ma2c
from train_mappo import make_envs, vec_reset, vec_step, dict_to_array, EVAL_SEEDS
from compare_algorithms import make_ma2c_predict_fn_from_model


def n_step_returns(rews, vals, dones_post, R, gamma):
    """agents/utils.py OnPolicyBuffer._add_R_Adv. rews, vals (T, n_agents),
    dones_post (T,), R (n_agents,) bootstrap. Returns Rs, Advs (T, n_agents)."""
    T = rews.shape[0]
    Rs = np.zeros_like(rews)
    for t in reversed(range(T)):
        R = rews[t] + gamma * R * (1.0 - dones_post[t])
        Rs[t] = R
    return Rs, Rs - vals


def full_eval(eval_env, model, fp, device):
    """Same yardstick as train_mappo.run_full_eval: one deterministic episode
    per scenario on EVAL_SEEDS, mean-per-agent local reward summed."""
    from compare_algorithms import run_episode_local_reward
    pf = make_ma2c_predict_fn_from_model(model, fp, eval_env, device)
    scores = [run_episode_local_reward(eval_env, pf, eval_env.possible_agents, route_idx=i,
                                       seed=EVAL_SEEDS[i % len(EVAL_SEEDS)])
              for i in range(len(eval_env.route_files))]
    return float(np.mean(scores)), pf.action_counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=300000,
                    help="Total decision-steps across all envs (n_step * num_envs * rounds), "
                         "the same count train_mappo.py uses")
    ap.add_argument("--num-envs", type=int, default=4)
    ap.add_argument("--n-step", type=int, default=40)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=40.0)
    ap.add_argument("--rmsp-alpha", type=float, default=0.99)
    ap.add_argument("--rmsp-eps", type=float, default=1e-5)
    ap.add_argument("--coop-gamma", type=float, default=0.9, help="MA2C spatial discount (coop_gamma)")
    ap.add_argument("--reward-norm", type=float, default=1.0)
    ap.add_argument("--reward-clip", type=float, default=2.0)
    ap.add_argument("--action-mode", type=str, default="phase", choices=["phase", "cyclic"])
    ap.add_argument("--eval-every", type=int, default=5120,
                    help="Decision-steps between evals (train_mappo: 10 updates x 128 x 4 = 5120)")
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--route-file", type=str,
                    default="routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml")
    ap.add_argument("--run-name", type=str, default="MA2C_phase")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    models_dir = os.path.join("models_ma2c", args.run_name)
    log_dir = os.path.join("logs_ma2c", args.run_name)
    best_path = os.path.join(models_dir, "best_ma2c.pt")
    if os.path.exists(best_path):
        # A fresh run's first eval would overwrite it (CLAUDE.md invariant).
        raise SystemExit(f"{best_path} exists - move it away or pick another --run-name")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    envs = make_envs(args.num_envs, "map.net.xml", args.route_file, 3600, "local", 0.5,
                     base_seed=args.seed, action_mode=args.action_mode)
    eval_env = env_creator({"net_file": "map.net.xml", "route_file": args.route_file,
                            "sim_max_time": 3600, "action_mode": args.action_mode,
                            "reward_mode": "local", "seed": args.seed + 9999})
    agents = envs[0].possible_agents
    n_agents = len(agents)
    fp = FingerprintObs(envs[0], args.coop_gamma)
    device = torch.device(args.device)
    model = MA2CAgents(n_agents, fp.n_s, fp.n_f, fp.n_a).to(device)
    model.set_action_mask(envs[0].action_mask_matrix())
    opt = TF1RMSprop(model.parameters(), lr=args.lr, alpha=args.rmsp_alpha, eps=args.rmsp_eps)

    B, T = args.num_envs, args.n_step
    executor = ThreadPoolExecutor(max_workers=B)
    obs13 = [dict_to_array(o, agents) for o, _ in vec_reset(envs, executor)]
    prev_pi = [fp.uniform.copy() for _ in range(B)]
    lstm = model.init_state(B)
    done_pre = np.ones(B, dtype=np.float32)          # "done before the first step" resets the LSTM
    ep_ret = np.zeros(B)
    finished = []

    rounds = max(1, args.timesteps // (T * B))
    print(f">> MA2C {args.run_name}: {rounds} rounds x {B} envs x {T} steps "
          f"(~{rounds * T * B} decision-steps), action_mode={args.action_mode}, "
          f"coop_gamma={args.coop_gamma}, obs {model.obs_dim} ({fp.n_s} state + {fp.n_f} fingerprint)")
    best, no_improve, step, next_eval = -float("inf"), 0, 0, args.eval_every
    log_rows, t0 = [], time.time()

    try:
        for rnd in range(1, rounds + 1):
            seg_state = lstm.clone()
            b_obs = np.zeros((T, B, n_agents, model.obs_dim), np.float32)
            b_act = np.zeros((T, B, n_agents), np.int64)
            b_rew = np.zeros((T, B, n_agents), np.float32)
            b_val = np.zeros((T, B, n_agents), np.float32)
            b_dpre = np.zeros((T, B), np.float32)
            b_dpost = np.zeros((T, B), np.float32)
            ents = []
            for t in range(T):
                x = np.stack([fp.build(obs13[e], prev_pi[e]) for e in range(B)], axis=1)   # (n_agents, B, d)
                probs, vals, lstm = model.step(torch.as_tensor(x, device=device),
                                               torch.as_tensor(done_pre, device=device), lstm)
                acts = torch.distributions.Categorical(probs=probs).sample()   # (n_agents, B)
                ents.append(float(-(probs * probs.clamp_min(1e-10).log()).sum(-1).mean()))
                p_np, a_np = probs.cpu().numpy(), acts.cpu().numpy()
                b_obs[t] = x.transpose(1, 0, 2)
                b_act[t], b_val[t], b_dpre[t] = a_np.T, vals.cpu().numpy().T, done_pre
                for e in range(B):
                    prev_pi[e] = p_np[:, e, :]                            # update_fingerprint(policy)
                results = vec_step(envs, [{agents[j]: int(a_np[j, e]) for j in range(n_agents)}
                                          for e in range(B)], executor)
                for e, (o, r, *_rest) in enumerate(results):
                    r_arr = np.array([r[a] for a in agents], dtype=np.float32)
                    ep_ret[e] += r_arr.mean()
                    rr = np.clip(fp.spatial_reward(r_arr) / args.reward_norm,
                                 -args.reward_clip, args.reward_clip)
                    b_rew[t, e] = rr
                    d = not envs[e].agents
                    b_dpost[t, e] = float(d)
                    done_pre[e] = float(d)
                    if d:
                        finished.append(ep_ret[e])
                        ep_ret[e] = 0.0
                        obs13[e] = dict_to_array(envs[e].reset()[0], agents)
                        prev_pi[e] = fp.uniform.copy()
                    else:
                        obs13[e] = dict_to_array(o, agents)
            step += T * B

            # bootstrap: forward(ob, False, 'v'), state not advanced
            x = np.stack([fp.build(obs13[e], prev_pi[e]) for e in range(B)], axis=1)
            _, v_last, _ = model.step(torch.as_tensor(x, device=device),
                                      torch.zeros(B, device=device), lstm)
            v_last = v_last.cpu().numpy()                                  # (n_agents, B)

            pls, vls = [], []
            for e in range(B):
                R0 = np.zeros(n_agents, np.float32) if b_dpost[-1, e] else v_last[:, e]
                Rs, Adv = n_step_returns(b_rew[:, e], b_val[:, e], b_dpost[:, e], R0, args.gamma)
                # agents/policies.py ACPolicy.prepare_loss, for all ten policies at
                # once; each loss is a mean over this env's T steps, per agent,
                # and the sum only puts them in one backward pass (no weight is
                # shared, so no gradient mixes between junctions).
                opt.zero_grad()
                pi, v, _ = model.run(torch.as_tensor(b_obs[:, e:e + 1].transpose(0, 2, 1, 3), device=device),
                                     torch.as_tensor(b_dpre[:, e:e + 1], device=device),
                                     seg_state[:, e:e + 1])
                pi, v = pi[:, :, 0], v[:, :, 0]                            # (T, N, n_a), (T, N)
                logp = pi.clamp(1e-10, 1.0).log()
                a = torch.as_tensor(b_act[:, e], device=device)            # (T, N)
                adv = torch.as_tensor(Adv, device=device)
                ret = torch.as_tensor(Rs, device=device)
                ent = -(pi * logp).sum(-1).mean(0)                          # (N,)
                pl = -(logp.gather(2, a.unsqueeze(-1)).squeeze(-1) * adv).mean(0)
                vl = ((ret - v) ** 2).mean(0) * 0.5 * args.vf_coef
                (pl + vl - args.ent_coef * ent).sum().backward()
                model.clip_grad_per_agent(args.max_grad_norm)
                opt.step()
                pls.append(float(pl.mean())), vls.append(float(vl.mean()))

            if rnd % 25 == 0 or rnd == 1:
                mean_ret = float(np.mean(finished[-12:])) if finished else float("nan")
                print(f"round {rnd}/{rounds} | step {step} | episodes {len(finished)} | "
                      f"mean ep return {mean_ret:.3f} | pg {np.mean(pls):.4f} | vf {np.mean(vls):.4f} | "
                      f"entropy {np.mean(ents):.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)
            row = {"round": rnd, "global_step": step, "episodes": len(finished),
                   "pg_loss": float(np.mean(pls)), "vf_loss": float(np.mean(vls)),
                   "entropy": float(np.mean(ents))}

            if step >= next_eval:
                next_eval += args.eval_every
                score, counts = full_eval(eval_env, model, fp, device)
                share = counts / max(1, counts.sum())
                print(f"  >> Eval @ step {step}: {score:.3f} (best {best:.3f}) | "
                      f"phase share {np.round(share, 3).tolist()}", flush=True)
                row["eval_score"] = score
                if score > best:
                    best, no_improve = score, 0
                    save_ma2c(model, best_path, coop_gamma=args.coop_gamma, step=step, eval_score=score)
                    with open(os.path.join(models_dir, "best_eval.txt"), "w") as f:
                        f.write(f"{best:.6f}\n")
                    print(f"  >> New best saved to {best_path}", flush=True)
                else:
                    no_improve += 1
                    print(f"  >> No improvement ({no_improve}/{args.patience})", flush=True)
                    if no_improve >= args.patience:
                        print(">> Early stopping")
                        log_rows.append(row)
                        break
            log_rows.append(row)
    except KeyboardInterrupt:
        print(">> interrupted")
    finally:
        save_ma2c(model, os.path.join(models_dir, "ma2c_final.pt"), coop_gamma=args.coop_gamma, step=step)
        if log_rows:
            with open(os.path.join(log_dir, "train_log.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in log_rows for k in r}))
                w.writeheader()
                w.writerows(log_rows)
        executor.shutdown(wait=False)
        for env in envs:
            env.close()
        eval_env.close()
        print(f">> done in {(time.time() - t0) / 3600:.2f} h, best eval {best:.3f}")


if __name__ == "__main__":
    main()
