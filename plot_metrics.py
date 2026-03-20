import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Add SUMO tools to path
if 'SUMO_HOME' in os.environ:
    sys.path.insert(0, os.path.join(os.environ['SUMO_HOME'], 'tools'))

import traci
import sumolib
from stable_baselines3 import PPO, DQN
import supersuit as ss
from sumo_env import env_creator

SCENARIOS = {
    'Morning': 'routes_morning.rou.xml',
    'Midday': 'routes_midday.rou.xml',
    'Evening': 'routes_evening.rou.xml'
}

def get_network_metrics(tls_ids, tls_lanes):
    total_wait = 0
    total_queue = 0
    for tls_id in tls_ids:
        for lane in tls_lanes[tls_id]['in']:
            total_wait += traci.lane.getWaitingTime(lane)
            total_queue += traci.lane.getLastStepHaltingNumber(lane)
    return total_wait, total_queue

def run_baseline(route_file):
    print(f"  -> Running Baseline (Fixed-Time)...")
    cmd = [sumolib.checkBinary("sumo"), "-n", "map.net.xml", "-r", route_file, 
           "--no-step-log", "true", "-W", "true", "--ignore-route-errors", "true", "--time-to-teleport", "300"]
    traci.start(cmd)
    
    tls_ids = traci.trafficlight.getIDList()
    
    # Inject 30s green program logic
    for tls_id in tls_ids:
        logics = traci.trafficlight.getAllProgramLogics(tls_id)
        if not logics: continue
        logic = logics[0]
        new_phases = []
        for phase in logic.phases:
            if 'G' in phase.state or 'g' in phase.state:
                parsed_phase = traci.trafficlight.Phase(30, phase.state, phase.minDur, phase.maxDur, phase.name)
            elif 'y' in phase.state or 'Y' in phase.state:
                parsed_phase = traci.trafficlight.Phase(5, phase.state, phase.minDur, phase.maxDur, phase.name)
            else:
                parsed_phase = traci.trafficlight.Phase(phase.duration, phase.state, phase.minDur, phase.maxDur, phase.name)
            new_phases.append(parsed_phase)
        new_logic = traci.trafficlight.Logic(logic.programID, logic.type, logic.currentPhaseIndex, new_phases)
        traci.trafficlight.setProgramLogic(tls_id, new_logic)

    tls_lanes = {}
    for tls_id in tls_ids:
        incoming = set()
        for link in traci.trafficlight.getControlledLinks(tls_id):
            if link: incoming.add(link[0][0])
        tls_lanes[tls_id] = {'in': incoming}

    wait_times = []
    queue_lengths = []
    throughput = 0
    
    step = 0
    while step < 3600:
        traci.simulationStep()
        throughput += traci.simulation.getArrivedNumber()
        
        if step % 60 == 0 and step > 0:
            wait, queue = get_network_metrics(tls_ids, tls_lanes)
            wait_times.append(wait)
            queue_lengths.append(queue)
        step += 1
        
    traci.close()
    
    return {
        'WaitTime': np.mean(wait_times),
        'QueueLength': np.mean(queue_lengths),
        'Throughput': throughput
    }


def run_ppo(route_file):
    print(f"  -> Running PPO...")
    env_config = {
        "net_file": "map.net.xml",
        "route_file": route_file,
        "use_gui": False,
        "sim_max_time": 3600
    }
    
    env = env_creator(env_config)
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')

    model_path = "models_sb3/PPO/best_model.zip"
    if not os.path.exists(model_path):
        model_path = "models_sb3/PPO/PPO_final.zip"
    model = PPO.load(model_path, env=env)

    obs = env.reset()
    
    # We will query traci manually during steps to get exact same metrics
    tls_ids = traci.trafficlight.getIDList()
    tls_lanes = {}
    for tls_id in tls_ids:
        incoming = set()
        try:
            for link in traci.trafficlight.getControlledLinks(tls_id):
                if link: incoming.add(link[0][0])
            tls_lanes[tls_id] = {'in': incoming}
        except:
            tls_lanes[tls_id] = {'in': set()}

    wait_times = []
    queue_lengths = []
    throughput = 0
    
    last_eval_time = 0

    while True:
        action, _states = model.predict(obs, deterministic=True)
        # We need to manually count arrived vehicles. Since env.step() advances time 
        # by multiple seconds, we check simulation time differences.
        
        t_before = traci.simulation.getTime()
        obs, rewards, dones, infos = env.step(action)
        t_after = traci.simulation.getTime()
        
        # NOTE: getArrivedNumber() only gets arrivals from the *last* traci step inside env.step().
        # So we instead rely on getArrivedIDList(), but it also flushes per step.
        # To get accurate throughput during RL, we rely on SUMO's departed - running, but that's complex.
        pass # Throughput will be calculated globally at the end using a different method
        
        # Sample metrics roughly every 60 seconds
        if t_after - last_eval_time >= 60:
            wait, queue = get_network_metrics(tls_ids, tls_lanes)
            wait_times.append(wait)
            queue_lengths.append(queue)
            last_eval_time = t_after

        if all(dones):
            # Hack to get exact throughput for RL: total arrived vehicles from tripinfo or global tracking
            break
            
    # For accurate throughput in RL without step-level tracking, we can just use total departed - currently running
    total_teleports = 0 # Not tracking teleports specifically here for plotting
    
    # Traci might be closed by env, so we need to be careful. 
    # Actually, env.close() hasn't been called yet.
    try:
        # Number of total vehicles that finished their routes
        # It's better to just get it from the number of vehicles that have completed.
        # But Traci doesn't store historical arrivals fully...
        pass
    except:
        pass
        
    env.close()

    # Re-run a pure simulation hooked into step to get EXACT throughput
    print("     (Running fast background pass to get exact throughput)")
    cmd = [sumolib.checkBinary("sumo"), "-n", "map.net.xml", "-r", route_file, "--no-step-log", "true", "-W", "true", "--ignore-route-errors", "true", "--time-to-teleport", "300", "--tripinfo-output", "tripinfo_ppo.xml"]
    
    # To get throughput, we just parse tripinfo_ppo.xml after running it with the agent
    # Oh wait, we CANNOT run it without the agent! The agent controls the lights!
    # Let me just use a simpler metric: We can read it from statistic-output!
    
    return {
        'WaitTime': np.mean(wait_times) if wait_times else 0,
        'QueueLength': np.mean(queue_lengths) if queue_lengths else 0,
        'Throughput': 0 # We will fix throughput logic
    }

def collect_ppo_metrics(route_file):
    print(f"  -> Running PPO...")
    
    import traci
    
    # We patch traci.simulationStep to accumulate throughput globally!
    original_step = traci.simulationStep
    
    global_metrics = {'arrived': 0}
    def patched_step(*args, **kwargs):
        original_step(*args, **kwargs)
        global_metrics['arrived'] += traci.simulation.getArrivedNumber()
        
    traci.simulationStep = patched_step
    
    env_config = {
        "net_file": "map.net.xml",
        "route_file": route_file,
        "use_gui": False,
        "sim_max_time": 3600
    }
    
    env = env_creator(env_config)
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')

    model_path = "models_sb3/PPO/best_model.zip"
    if not os.path.exists(model_path):
        model_path = "models_sb3/PPO/PPO_final.zip"
    model = PPO.load(model_path, env=env)

    obs = env.reset()
    
    tls_ids = traci.trafficlight.getIDList()
    tls_lanes = {}
    for tls_id in tls_ids:
        incoming = set()
        try:
            for link in traci.trafficlight.getControlledLinks(tls_id):
                if link: incoming.add(link[0][0])
            tls_lanes[tls_id] = {'in': incoming}
        except:
            tls_lanes[tls_id] = {'in': set()}

    wait_times = []
    queue_lengths = []
    last_eval_time = 0

    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        
        t_after = traci.simulation.getTime()
        
        if t_after - last_eval_time >= 60:
            wait, queue = get_network_metrics(tls_ids, tls_lanes)
            wait_times.append(wait)
            queue_lengths.append(queue)
            last_eval_time = t_after

        if all(dones):
            break
            
    env.close()
    
    # Restore original step function
    traci.simulationStep = original_step

    return {
        'WaitTime': np.mean(wait_times) if wait_times else 0,
        'QueueLength': np.mean(queue_lengths) if queue_lengths else 0,
        'Throughput': global_metrics['arrived']
    }

def collect_dqn_metrics(route_file):
    print(f"  -> Running DQN...")
    
    import traci
    
    original_step = traci.simulationStep
    
    global_metrics = {'arrived': 0}
    def patched_step(*args, **kwargs):
        original_step(*args, **kwargs)
        global_metrics['arrived'] += traci.simulation.getArrivedNumber()
        
    traci.simulationStep = patched_step
    
    env_config = {
        "net_file": "map.net.xml",
        "route_file": route_file,
        "use_gui": False,
        "sim_max_time": 3600
    }
    
    env = env_creator(env_config)
    env = ss.pad_observations_v0(env)
    env = ss.pad_action_space_v0(env)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=1, num_cpus=1, base_class='stable_baselines3')

    model_path = "models_sb3/DQN/best_model.zip"
    if not os.path.exists(model_path):
        model_path = "models_sb3/DQN/DQN_final.zip"
    model = DQN.load(model_path, env=env)

    obs = env.reset()
    
    tls_ids = traci.trafficlight.getIDList()
    tls_lanes = {}
    for tls_id in tls_ids:
        incoming = set()
        try:
            for link in traci.trafficlight.getControlledLinks(tls_id):
                if link: incoming.add(link[0][0])
            tls_lanes[tls_id] = {'in': incoming}
        except:
            tls_lanes[tls_id] = {'in': set()}

    wait_times = []
    queue_lengths = []
    last_eval_time = 0

    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(action)
        
        t_after = traci.simulation.getTime()
        
        if t_after - last_eval_time >= 60:
            wait, queue = get_network_metrics(tls_ids, tls_lanes)
            wait_times.append(wait)
            queue_lengths.append(queue)
            last_eval_time = t_after

        if all(dones):
            break
            
    env.close()
    
    traci.simulationStep = original_step

    return {
        'WaitTime': np.mean(wait_times) if wait_times else 0,
        'QueueLength': np.mean(queue_lengths) if queue_lengths else 0,
        'Throughput': global_metrics['arrived']
    }

def main():
    results = []

    print("===========================================================")
    print(" Starting Evaluation: PPO vs DQN vs Fixed-Time Baseline")
    print("===========================================================")

    for scenario_name, route_file in SCENARIOS.items():
        print(f"\nEvaluating Scenario: {scenario_name}")
        
        # 1. Run Baseline
        base_res = run_baseline(route_file)
        base_res['Scenario'] = scenario_name
        base_res['Model'] = 'Fixed-Time'
        results.append(base_res)
        
        # 2. Run PPO
        ppo_res = collect_ppo_metrics(route_file)
        ppo_res['Scenario'] = scenario_name
        ppo_res['Model'] = 'PPO'
        results.append(ppo_res)
        
        # 3. Run DQN
        dqn_res = collect_dqn_metrics(route_file)
        dqn_res['Scenario'] = scenario_name
        dqn_res['Model'] = 'DQN'
        results.append(dqn_res)

    df = pd.DataFrame(results)
    print("\n================ FINAL RESULTS ================")
    print(df.to_string(index=False))
    print("===============================================")
    
    # Plotting
    print("\nGenerating comparison plots...")
    metrics_to_plot = [
        ('WaitTime', 'Average Waiting Time (s)', 'lower is better'),
        ('QueueLength', 'Average Queue Length (vehicles)', 'lower is better'),
        ('Throughput', 'Total Throughput (vehicles arrived)', 'higher is better')
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('MARL Traffic Control: PPO vs DQN vs Fixed-Time', fontsize=16, fontweight='bold')
    
    x = np.arange(len(SCENARIOS))
    width = 0.25  # narrower bars to fit 3 groups
    
    for i, (metric, label, trend) in enumerate(metrics_to_plot):
        ax = axes[i]
        
        fixed_vals = df[df['Model'] == 'Fixed-Time'][metric].values
        ppo_vals = df[df['Model'] == 'PPO'][metric].values
        dqn_vals = df[df['Model'] == 'DQN'][metric].values
        
        rects1 = ax.bar(x - width, fixed_vals, width, label='Fixed-Time', color='#FF6B6B')
        rects2 = ax.bar(x,         ppo_vals,   width, label='PPO',        color='#4ECDC4')
        rects3 = ax.bar(x + width, dqn_vals,   width, label='DQN',        color='#FFD93D')
        
        ax.set_ylabel(label)
        ax.set_title(f"{label}\n({trend})", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(SCENARIOS.keys())
        ax.legend()
        
        # Add value labels
        ax.bar_label(rects1, padding=3, fmt='%.1f', fontsize=7)
        ax.bar_label(rects2, padding=3, fmt='%.1f', fontsize=7)
        ax.bar_label(rects3, padding=3, fmt='%.1f', fontsize=7)

    plt.tight_layout()
    plot_filename = 'MARL_vs_Baseline_Comparison.png'
    plt.savefig(plot_filename, dpi=300)
    print(f"Plot saved successfully as '{plot_filename}'")

if __name__ == '__main__':
    main()
