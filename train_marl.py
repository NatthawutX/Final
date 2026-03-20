import os
import argparse
import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from sumo_env import env_creator

#python train_marl.py --algo PPO
#python train_marl.py --algo DQN
#python train_marl.py --algo DDQN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "DQN", "DDQN"], help="RL Algorithm to use")
    parser.add_argument("--episodes", type=int, default=50, help="Number of training episodes")
    parser.add_argument("--workers", type=int, default=2, help="Number of parallel rollout workers (SUMO instances)")
    parser.add_argument("--gui", action="store_true", help="Run SUMO with GUI during training")
    args = parser.parse_args()

    ray.init()

    # Define simple mapping function for Ray RLlib compatibility
    def sumo_env_creator(env_config):
        from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
        
        # Instantiate base Parallel Env
        env = env_creator(env_config)
        return ParallelPettingZooEnv(env)

    # Register the environment
    env_name = "sumo_net_v0"
    register_env(env_name, sumo_env_creator)

    # Base configuration for intersection agents
    env_config = {
        "net_file": "map.net.xml",
        "route_file": "routes.rou.xml",
        "target_tls": None,  # None means control all traffic lights in the network
        "use_gui": args.gui,
        "sim_max_time": 3600
    }
    
    # We need to extract the target_tls list to build the Multi-Agent policy map
    import sumolib
    net = sumolib.net.readNet(env_config["net_file"])
    all_tls = [tl.getID() for tl in net.getTrafficLights()]

    from ray.rllib.algorithms.dqn import DQNConfig

    # Setup PPO Configuration
    if args.algo == "PPO":
        config = (
            PPOConfig()
            .environment(env=env_name, env_config=env_config)
            .framework("torch")
            .env_runners(num_env_runners=args.workers, num_envs_per_env_runner=1) # Parallel SUMO instances
            # Use multi-agent dictionaries mapping policies to agents
            .multi_agent(
                policies={
                    agent_id: (None, None, None, {}) 
                    for agent_id in all_tls
                },
                policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: agent_id,
            )
            .training(
                lr=5e-5,
                gamma=0.99,
                lambda_=0.95,
                vf_loss_coeff=0.5,
                entropy_coeff=0.01,
                train_batch_size=4000,
                minibatch_size=256,       # Optimize learning efficiency
                num_epochs=10,            # Multiple passes over the same batch
                clip_param=0.2            # Stabilize policy updates
            )
        )
    elif args.algo in ["DQN", "DDQN"]:
        config = (
            DQNConfig()
            .environment(env=env_name, env_config=env_config)
            .framework("torch")
            .env_runners(num_env_runners=args.workers) # Parallel Experience Collection
            .multi_agent(
                policies={
                    agent_id: (None, None, None, {}) 
                    for agent_id in all_tls
                },
                policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: agent_id,
            )
            .training(
                lr=1e-4,
                gamma=0.99,
                train_batch_size=512,
                double_q=(args.algo == "DDQN"),
                target_network_update_freq=500,
                replay_buffer_config={
                    "type": "MultiAgentReplayBuffer",
                    "capacity": 50000,
                },
                num_steps_sampled_before_learning_starts=1000
            )
            .exploration(exploration_config={"type": "EpsilonGreedy", "initial_epsilon": 1.0, "final_epsilon": 0.05, "epsilon_timesteps": 10000})
        )
    else:
        print("Invalid Algorithm.")
        return

    # Train
    print(f"Starting Training for {args.algo} across {args.episodes} iterations...")
    algo = config.build()
    
    # Early Stopping Variables
    best_reward = -float('inf')
    patience = 10
    no_improve_count = 0
    
    for i in range(args.episodes):
        result = algo.train()
        mean_reward = result['env_runners']['episode_reward_mean']
        mean_length = result['env_runners']['episode_len_mean']
        
        print(f"Iter: {i+1} | "
              f"Mean Reward: {mean_reward:.2f} | "
              f"Episode Length: {mean_length:.2f}")

        # Early Stopping Check
        if mean_reward > best_reward:
            best_reward = mean_reward
            no_improve_count = 0
            # Save the best model
            checkpoint_dir = algo.save()
            print(f"➜ New Best Model! Checkpoint saved in: {checkpoint_dir}")
        else:
            no_improve_count += 1
            print(f"⚠ No improvement ({no_improve_count}/{patience})")
            
        if no_improve_count >= patience:
            print(f"\n🛑 Early stopping triggered! No improvement for {patience} consecutive iterations.")
            print(f"Best Mean Target Reward: {best_reward:.2f}")
            break

    ray.shutdown()

if __name__ == "__main__":
    main()
