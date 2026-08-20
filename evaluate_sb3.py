import argparse
import os
import time
from stable_baselines3 import PPO, DQN, A2C, SAC
from sb3_contrib import QRDQN
import supersuit as ss
from sumo_env import env_creator

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "DQN", "A2C", "QRDQN", "SAC"], help="RL Algorithm to use")
    parser.add_argument("--gui", action="store_true", help="Run SUMO with GUI to visualize the agents")
    parser.add_argument("--episodes", type=int, default=1, help="Number of simulation episodes to run")
    parser.add_argument("--reward-mode", type=str, default="local", choices=["local", "team", "mixed"],
                         help="Must match the reward mode the model was trained with")
    parser.add_argument("--reward-alpha", type=float, default=0.5,
                         help="Must match the --reward-alpha the model was trained with (if --reward-mode=mixed)")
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

    # Initialize Base Environment
    env = env_creator(env_config)

    # Apply SuperSuit Wrapper for Parameter Sharing (Same as Training)
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')

    # Load Model (Prioritize the Best Model from EvalCallback)
    algo_dir = args.algo if args.reward_mode == "local" else f"{args.algo}_{args.reward_mode}"
    model_path = f"models_sb3/{algo_dir}/best_model.zip"
    if not os.path.exists(model_path):
        model_path = f"models_sb3/{algo_dir}/{args.algo}_final.zip"
        
    if not os.path.exists(model_path):
        print(f"Error: Could not find trained model at '{model_path}'. Please train the model first.")
        return
        
    print(f"\n>> Loading {args.algo} model from '{model_path}'...")
    
    if args.algo == "PPO":
        model = PPO.load(model_path, env=env)
    elif args.algo == "DQN":
        model = DQN.load(model_path, env=env)
    elif args.algo == "QRDQN":
        model = QRDQN.load(model_path, env=env)
    elif args.algo == "A2C":
        model = A2C.load(model_path, env=env)
    elif args.algo == "SAC":
        raise ValueError("SB3 SAC requires a Box (continuous) action space. The current SUMO environment uses Discrete(2) actions. You must change the action space to use SAC.")

    # Run Evaluation Loop
    print("\n>> Starting GUI Simulation... Press Ctrl+C in terminal to stop.")
    
    try:
        for ep in range(args.episodes):
            print(f"--- Starting Episode {ep + 1}/{args.episodes} ---")
            obs = env.reset()
            total_rewards = 0
            steps = 0
            
            while True:
                # Predict optimal action (deterministic=True for evaluation)
                action, _states = model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = env.step(action)
                
                total_rewards += sum(rewards)
                steps += 1
                
                if args.gui:
                    time.sleep(0.01) # Add a slight delay so human eyes can track the cars
                
                if all(dones):
                    print(f">> Episode {ep + 1} finished! Total Steps: {steps}, Total Reward: {total_rewards:.2f}\n")
                    break
    except KeyboardInterrupt:
        print("\n>> Simulation stopped by user.")
    finally:
        env.close()
        print(">> Environment closed successfully.")

if __name__ == "__main__":
    main()
