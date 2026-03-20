# Intelligent Traffic Signal Control with Multi-Agent Reinforcement Learning (MARL)

This project implements an intelligent traffic signal control system using Multi-Agent Reinforcement Learning (MARL) integrated with the **SUMO (Simulation of Urban MObility)** traffic simulator. 

## Overview
The system employs **Proximal Policy Optimization (PPO)** and **Deep Q-Network (DQN)** algorithms to simultaneously control traffic signals at 10 intersections. The simulation environments are built using realistic traffic volume data (Turning Counts) collected from actual intersections across three different time periods: Morning, Midday, and Evening.

## Key Features
- **Multi-Agent Control**: 10 distinct traffic light agents working together using Parameter Sharing via `SuperSuit`.
- **Custom Reward Function**: A comprehensive reward design considering wait times (Presslight), queue lengths, starvation, pressure, and deadlock (teleport) penalties.
- **Algorithms**: Implementations of both PPO and DQN from `stable-baselines3`.
- **Evaluation Tools**: Scripts to evaluate the models against a baseline Fixed-Time control system and plot comparative metrics.

## Requirements
- Python 3.10+
- [SUMO (Simulation of Urban MObility)](https://eclipse.dev/sumo/)
- `stable-baselines3`
- `supersuit`
- `pettingzoo`
- `traci`
- `sumolib`
- `matplotlib`, `pandas`, `numpy`

## Usage

1. **Train Models**:
   ```bash
   python train_sb3.py
   ```
2. **Evaluate Trained Models**:
   ```bash
   python evaluate_sb3.py
   ```
3. **Run Fixed-Time Baseline**:
   ```bash
   python run_baseline.py
   ```
4. **Plot Comparison Metrics**:
   ```bash
   python plot_metrics.py
   ```

## Repository Structure
- `sumo_env.py`: The custom PettingZoo ParallelEnv for SUMO.
- `train_sb3.py` & `evaluate_sb3.py`: Training and evaluation scripts.
- `generate_routes.py`: Converts raw turning counts into SUMO `.rou.xml` files.
- `map.net.xml` & `map.sumocfg`: SUMO network and configuration files.
- `routes_*.rou.xml`: Traffic demand scenarios for 3 different time periods.
- `models_sb3/`: Contains the trained PPO and DQN models.
