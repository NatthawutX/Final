import argparse
import os
import glob
from stable_baselines3 import PPO, DQN, A2C, SAC
from stable_baselines3.ppo import MlpPolicy as PPOMlp
from stable_baselines3.dqn import MlpPolicy as DQNMlp
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
import supersuit as ss

from sumo_env import env_creator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "DQN", "A2C", "QRDQN", "SAC"], help="RL Algorithm to use")
    parser.add_argument("--timesteps", type=int, default=100000, help="Total timesteps to train")
    parser.add_argument("--gui", action="store_true", help="Run SUMO with GUI during training")
    parser.add_argument("--resume", action="store_true", help="Resume training from the last saved model")
    parser.add_argument("--reward-mode", type=str, default="local", choices=["local", "team", "mixed"],
                         help="Per-agent reward ('local'), network-averaged reward ('team'), or a blend ('mixed')")
    parser.add_argument("--reward-alpha", type=float, default=0.5,
                         help="Blend weight for --reward-mode=mixed: (1-alpha)*local + alpha*team")
    args = parser.parse_args()

    # Create PettingZoo Parallel Env
    env_config = {
        "net_file": "map.net.xml",
        "route_file": "routes_morning.rou.xml,routes_midday.rou.xml,routes_evening.rou.xml",
        "use_gui": args.gui,
        "sim_max_time": 3600,
        "reward_mode": args.reward_mode,
        "reward_alpha": args.reward_alpha,
    }
    
    # 1. Initialize Base Environment
    env = env_creator(env_config)

    # 2. Apply SuperSuit Wrapper for Parameter Sharing
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')
    
    from stable_baselines3.common.vec_env import VecMonitor
    env = VecMonitor(env)

    # 3. Create Evaluation Environment for Early Stopping
    eval_env = env_creator(env_config)
    eval_env = ss.pad_observations_v0(eval_env)
    eval_env = ss.pad_action_space_v0(eval_env)
    eval_env = ss.pettingzoo_env_to_vec_env_v1(eval_env)
    eval_env = ss.concat_vec_envs_v1(eval_env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')
    eval_env = VecMonitor(eval_env)

    # Models Directory (suffix by reward mode so ablation runs don't collide
    # with each other or with the pre-refactor "local"-only baseline models)
    algo_dir = args.algo if args.reward_mode == "local" else f"{args.algo}_{args.reward_mode}"
    models_dir = f"models_sb3/{algo_dir}"
    log_dir = f"logs_sb3/{algo_dir}"
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"\n>> Starting Training: {args.algo} (Stable Baselines3 MARL Parameter Sharing)")
    print(f"Total Intersections: 10")
    print(f"Total Timesteps: {args.timesteps}\n")
    
    # Early Stopping Callback Setup
    stop_train_callback = StopTrainingOnNoModelImprovement(max_no_improvement_evals=5, min_evals=5, verbose=1)
    eval_callback = EvalCallback(
        eval_env, 
        eval_freq=max(1000, args.timesteps // 20), 
        callback_after_eval=stop_train_callback, 
        verbose=1, 
        best_model_save_path=models_dir
    )

    if args.algo == "PPO":
        model = PPO(
            PPOMlp, 
            env, 
            verbose=1, 
            learning_rate=0.0003, 
            n_steps=2048,           # Gather more experience before updating
            batch_size=256,         # Stable gradient updates
            n_epochs=10,            # Multiple passes for efficiency
            gamma=0.99,             # Discount factor
            gae_lambda=0.95,        # Generalized Advantage Estimation
            clip_range=0.2,         # Surrogate clipping
            ent_coef=0.01,          # Exploration incentive
            tensorboard_log=log_dir
        )
    elif args.algo == "DQN":
        model = DQN(
            DQNMlp, 
            env, 
            verbose=1, 
            learning_rate=0.0001, 
            buffer_size=100000,     # Large memory buffer
            learning_starts=5000,   # Ensure enough random experiences
            batch_size=256, 
            target_update_interval=500, # Stabilize Q-targets
            exploration_fraction=0.2,   # 20% of time spent dropping epsilon
            exploration_final_eps=0.05, # Base randomness
            tensorboard_log=log_dir
        )
    elif args.algo == "QRDQN":
        model = QRDQN(
            "MlpPolicy", 
            env, 
            verbose=1, 
            learning_rate=0.0001, 
            buffer_size=100000, 
            learning_starts=5000, 
            batch_size=256, 
            target_update_interval=500, 
            exploration_fraction=0.2, 
            exploration_final_eps=0.05, 
            tensorboard_log=log_dir
        )
    elif args.algo == "A2C":
        model = A2C(
            "MlpPolicy", 
            env, 
            verbose=1, 
            learning_rate=0.0003, 
            n_steps=5, 
            ent_coef=0.01, 
            tensorboard_log=log_dir
        )
    elif args.algo == "SAC":
        raise ValueError("SB3 SAC requires a Box (continuous) action space. The current SUMO environment uses Discrete(2) actions. You must change the action space to use SAC.")

    if args.resume:
        model_path_final = os.path.join(models_dir, f"{args.algo}_final.zip")
        model_path_best = os.path.join(models_dir, "best_model.zip")
        load_path = model_path_final if os.path.exists(model_path_final) else (model_path_best if os.path.exists(model_path_best) else None)
        
        if load_path:
            print(f"\n>> Continuing training from saved model: {load_path}")
            if args.algo == "PPO": model = PPO.load(load_path, env=env, tensorboard_log=log_dir)
            elif args.algo == "DQN": model = DQN.load(load_path, env=env, tensorboard_log=log_dir)
            elif args.algo == "QRDQN": model = QRDQN.load(load_path, env=env, tensorboard_log=log_dir)
            elif args.algo == "A2C": model = A2C.load(load_path, env=env, tensorboard_log=log_dir)
        else:
            print(f"\n>> No saved model found for {args.algo}. Starting fresh training instead.")

    # Train the Model
    try:
        model.learn(total_timesteps=args.timesteps, tb_log_name=f"{args.algo}_run", callback=eval_callback, reset_num_timesteps=not args.resume)
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted manually.")
    
    # Save the Final Model
    model_path = os.path.join(models_dir, f"{args.algo}_final")
    model.save(model_path)
    print(f">> Model saved successfully at: {model_path}.zip")

    env.close()

if __name__ == "__main__":
    main()
