import os
import sys
import numpy as np
import gymnasium as gym
from pettingzoo import ParallelEnv

if 'SUMO_HOME' in os.environ:
    sys.path.insert(0, os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import sumolib

class SumoMultiAgentEnv(ParallelEnv):
    metadata = {'render_modes': ['human', 'rgb_array'], "name": "sumo_marl_v0"}

    def __init__(self, net_file="map.net.xml", route_file="routes.rou.xml", 
                 target_tls=None, use_gui=False, sim_max_time=3600):
        super().__init__()
        self.net_file = net_file
        
        # Support multiple route files separated by comma (e.g. for different scenarios)
        self.route_files = route_file.split(',') if isinstance(route_file, str) else route_file
        
        self.use_gui = use_gui
        self.sim_max_time = sim_max_time
        self.render_mode = None
        
        # Configurable timing constants
        self.yellow_duration = 5   # seconds for yellow clearance (replaces old 4s yellow + 3s all-red)
        self.min_green = 10        # minimum green time per decision step
        self.max_green = 60        # force switch after this many seconds of green
        
        # Parse network topology with sumolib (for neighbor discovery)
        net = sumolib.net.readNet(self.net_file)

        # 1. Start SUMO to parse traffic lights and lanes
        sumo_binary = sumolib.checkBinary('sumo')
        selected_route_init = self.route_files[0] if isinstance(self.route_files, list) else self.route_files
        traci.start([sumo_binary, "-n", self.net_file, "-r", selected_route_init, 
                     "--no-step-log", "true", "-W", "true", "--ignore-route-errors", "true"])

        # Dynamically find all traffic lights if not specified
        if target_tls is None:
            self.target_tls = [tl.getID() for tl in net.getTrafficLights()]
        else:
            self.target_tls = target_tls

        self.agents = self.target_tls
        self.possible_agents = self.agents[:]

        self.tls_phases = {}
        self.tls_lanes = {}           # Incoming lanes (for observation + reward)
        self.tls_outgoing_lanes = {}  # Outgoing lanes (for pressure-based reward)
        
        # 2. Parse phases and lanes for each target traffic light
        for tls_id in self.agents:
            logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            program_id = logic.programID
            phases = logic.getPhases()
            green_phases = []
            yellow_dict = {}
            
            for i, phase in enumerate(phases):
                if 'G' in phase.state or 'g' in phase.state:
                    green_phases.append(i)
                    if i + 1 < len(phases):
                        yellow_dict[i] = i + 1
                    else:
                        yellow_dict[i] = 0
            
            self.tls_phases[tls_id] = {
                'logic': logic,
                'program_id': program_id,
                'green_indices': green_phases,
                'yellow_dict': yellow_dict,
                'current_green_idx': 0,
                'time_since_last_change': 0
            }
            
            # Parse controlled lanes (both incoming and outgoing)
            controlled_links = traci.trafficlight.getControlledLinks(tls_id)
            incoming_lanes = set()
            outgoing_lanes = set()
            for link in controlled_links:
                if link:
                    incoming_lanes.add(link[0][0])
                    outgoing_lanes.add(link[0][1])
            self.tls_lanes[tls_id] = list(incoming_lanes)
            self.tls_outgoing_lanes[tls_id] = list(outgoing_lanes)

        # 3. Build neighbor adjacency map using network topology
        #    Two TLS are neighbors if connected via a direct edge
        #    This helps differentiate agents under parameter sharing (SB3 + SuperSuit)
        tls_node_ids = set(self.target_tls)
        self.tls_neighbors = {tls_id: [] for tls_id in self.agents}
        
        for tls_id in self.agents:
            neighbors = set()
            try:
                node = net.getNode(tls_id)
                if node is not None:
                    # Check outgoing edges → destination nodes
                    for edge in node.getOutgoing():
                        to_id = edge.getToNode().getID()
                        if to_id in tls_node_ids and to_id != tls_id:
                            neighbors.add(to_id)
                    # Check incoming edges → source nodes
                    for edge in node.getIncoming():
                        from_id = edge.getFromNode().getID()
                        if from_id in tls_node_ids and from_id != tls_id:
                            neighbors.add(from_id)
            except Exception:
                pass  # If node not found, neighbor list stays empty
            self.tls_neighbors[tls_id] = list(neighbors)

        traci.close()

        # Observation Space = Queue lengths + Current phase + Neighbor avg queue + Neighbor max queue
        self.observation_spaces = {
            tls_id: gym.spaces.Box(
                low=0.0, high=10.0, 
                shape=(len(self.tls_lanes[tls_id]) + 3,),  # +1 phase, +2 neighbor features
                dtype=np.float32
            )
            for tls_id in self.possible_agents
        }

        # Action Space = 0 (Extend Current Green Phase) or 1 (Switch to Next Green Phase)
        self.action_spaces = {
            tls_id: gym.spaces.Discrete(2)
            for tls_id in self.possible_agents
        }
        
        self.last_measure = {}

    def reset(self, seed=None, options=None):
        if hasattr(traci, 'isLoaded') and traci.isLoaded():
            traci.close()
            
        # Select a random route file if multiple are provided
        import random
        selected_route = random.choice(self.route_files)
        
        sumo_binary = sumolib.checkBinary('sumo-gui') if self.use_gui else sumolib.checkBinary('sumo')
        sumo_cmd = [
            sumo_binary, 
            "-n", self.net_file, 
            "-r", selected_route, 
            "--no-step-log", "true",
            "-W", "true",
            "--ignore-route-errors", "true",
            "--time-to-teleport", "300",
            "--random" if seed is None else f"--seed={seed}"
        ]
        
        traci.start(sumo_cmd)
        
        self.agents = self.possible_agents[:]
        self.sim_step = 0
        
        for agent in self.agents:
            self.last_measure[agent] = {"total_waiting": 0.0}
            self.tls_phases[agent]['current_green_idx'] = 0
            self.tls_phases[agent]['time_since_last_change'] = 0
            
        observations = {agent: self._compute_observation(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        
        return observations, infos

    def step(self, actions):
        # =====================================================
        # 1. Apply Actions (Determine which agents switch phase)
        # =====================================================
        pending_green_phases = {}
        for agent, action in actions.items():
            
            # Safety net: force switch if green time exceeded max
            if action == 0 and self.tls_phases[agent]['time_since_last_change'] >= self.max_green:
                action = 1

            if action == 1:
                current_green_idx = self.tls_phases[agent]['current_green_idx']
                next_green_idx = (current_green_idx + 1) % len(self.tls_phases[agent]['green_indices'])
                
                current_sumo_phase = self.tls_phases[agent]['green_indices'][current_green_idx]
                next_sumo_phase = self.tls_phases[agent]['green_indices'][next_green_idx]
                
                # Set yellow phase using SUMO's native phase definition (safe, stays in program)
                yellow_idx = self.tls_phases[agent]['yellow_dict'].get(current_sumo_phase)
                if yellow_idx is not None:
                    traci.trafficlight.setPhase(agent, yellow_idx)
                    
                pending_green_phases[agent] = next_sumo_phase
                self.tls_phases[agent]['current_green_idx'] = next_green_idx
                self.tls_phases[agent]['time_since_last_change'] = 0
            # Note: time_since_last_change for extending agents is updated AFTER yellow is determined

        # =====================================================
        # 2. Yellow Clearance (SUMO native phases only)
        #    NO manual setRedYellowGreenState — this was causing
        #    traffic lights to get stuck in all-red "online" mode
        #    Non-switching agents continue their green normally
        # =====================================================
        self.step_teleports = 0
        yellow_time = self.yellow_duration if pending_green_phases else 0
        
        for _ in range(yellow_time):
            traci.simulationStep()
            self.sim_step += 1
            self.step_teleports += traci.simulation.getStartingTeleportNumber()

        # =====================================================
        # 3. Apply New Green Phases directly
        #    Using setProgram + setPhase keeps TLS in its
        #    native program — no risk of "online" mode lockup
        # =====================================================
        for agent, next_sumo_phase in pending_green_phases.items():
            program_id = self.tls_phases[agent]['program_id']
            traci.trafficlight.setProgram(agent, program_id)
            traci.trafficlight.setPhase(agent, next_sumo_phase)

        # =====================================================
        # 4. Update time tracking for NON-switching agents
        #    Account for both yellow clearance + main green time
        # =====================================================
        total_step_time = yellow_time + self.min_green
        for agent in self.agents:
            if agent not in pending_green_phases:
                self.tls_phases[agent]['time_since_last_change'] += total_step_time

        # =====================================================
        # 5. Simulate Main Green Phase (minimum green time)
        # =====================================================
        is_done = False
        try:
            for _ in range(self.min_green):
                traci.simulationStep()
                self.sim_step += 1
                self.step_teleports += traci.simulation.getStartingTeleportNumber()
                
                if traci.simulation.getMinExpectedNumber() <= 0:
                    is_done = True
                    break
        except traci.exceptions.FatalTraCIError:
            is_done = True

        if self.sim_step >= self.sim_max_time:
            is_done = True

        # =====================================================
        # 6. Compute Observations, Rewards, Dones
        # =====================================================
        observations = {}
        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}

        for agent in self.agents:
            try:
                obs = self._compute_observation(agent)
                reward = self._compute_reward(agent)
            except traci.exceptions.FatalTraCIError:
                obs = np.zeros(self.observation_space(agent).shape, dtype=np.float32)
                reward = 0.0
            
            observations[agent] = obs
            rewards[agent] = reward
            terminations[agent] = is_done
            truncations[agent] = False
            infos[agent] = {}

        if is_done:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _compute_observation(self, agent):
        """State: [queue_lane_1, ..., queue_lane_N, current_phase, avg_neighbor_queue, max_neighbor_queue]"""
        # Own queue lengths (normalized by 20)
        queue_lengths = []
        for lane in self.tls_lanes[agent]:
            queue = traci.lane.getLastStepHaltingNumber(lane) / 20.0
            queue_lengths.append(queue)
            
        # Current phase (normalized 0-1)
        current_phase = self.tls_phases[agent]['current_green_idx'] / max(1.0, float(len(self.tls_phases[agent]['green_indices'])))
        
        # Neighbor features — helps differentiate agents under parameter sharing
        # Without this, all agents with similar local queues produce identical actions
        neighbor_queues = []
        for neighbor_id in self.tls_neighbors[agent]:
            for lane in self.tls_lanes[neighbor_id]:
                try:
                    neighbor_queues.append(traci.lane.getLastStepHaltingNumber(lane) / 20.0)
                except traci.exceptions.TraCIException:
                    pass
        
        avg_neighbor_queue = float(np.mean(neighbor_queues)) if neighbor_queues else 0.0
        max_neighbor_queue = float(np.max(neighbor_queues)) if neighbor_queues else 0.0
        
        obs = np.array(queue_lengths + [current_phase, avg_neighbor_queue, max_neighbor_queue], dtype=np.float32)
        return obs

    def _compute_reward(self, agent):
        """Reward: Presslight (Δ waiting) + Queue penalty + Starvation penalty + Pressure penalty."""
        current_waiting = 0
        max_lane_waiting = 0
        
        for lane in self.tls_lanes[agent]:
            lane_wait = traci.lane.getWaitingTime(lane)
            current_waiting += lane_wait
            if lane_wait > max_lane_waiting:
                max_lane_waiting = lane_wait
            
        # 1. Base Reward: negative change in total waiting time (Presslight concept)
        base_reward = self.last_measure[agent]["total_waiting"] - current_waiting
        
        # 2. Queue penalty: penalize for total halting vehicles
        queue_penalty = sum([traci.lane.getLastStepHaltingNumber(lane) for lane in self.tls_lanes[agent]])
        
        # 3. Starvation penalty: exponential if any single lane waits too long
        starvation_penalty = (max_lane_waiting / 50.0) ** 2
        
        # 4. Pressure penalty: incoming_vehicles - outgoing_vehicles
        #    High pressure = vehicles piling up, not flowing through = bad
        incoming_vehicles = sum([traci.lane.getLastStepVehicleNumber(lane) for lane in self.tls_lanes[agent]])
        outgoing_vehicles = sum([traci.lane.getLastStepVehicleNumber(lane) for lane in self.tls_outgoing_lanes.get(agent, [])])
        pressure = max(0, incoming_vehicles - outgoing_vehicles)
        # 5. Teleport penalty (Massive negative reward)
        # If any vehicle in the entire network teleported this step AND this agent
        # is currently starving vehicles (max waiting > 200s), blame this agent.
        teleport_penalty = 0
        if self.step_teleports > 0 and max_lane_waiting > 200:
            teleport_penalty = 50.0 * self.step_teleports
            
        self.last_measure[agent]["total_waiting"] = current_waiting
        
        return (base_reward - (0.5 * queue_penalty) - starvation_penalty - (0.3 * pressure) - teleport_penalty) / 100.0

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def render(self):
        pass

    def close(self):
        if hasattr(traci, 'isLoaded') and traci.isLoaded():
            traci.close()

def env_creator(config):
    return SumoMultiAgentEnv(**config)
