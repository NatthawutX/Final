import os
import sys
import random
import numpy as np
import gymnasium as gym
from pettingzoo import ParallelEnv

if 'SUMO_HOME' in os.environ:
    sys.path.insert(0, os.path.join(os.environ['SUMO_HOME'], 'tools'))
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import sumolib

_label_counter = 0

def _next_label():
    """Unique traci connection label, so multiple env instances (same process
    or not) never collide - required for parallel SUMO instances (Phase 0.5)."""
    global _label_counter
    _label_counter += 1
    return f"sumo_env_{os.getpid()}_{_label_counter}"


NEIGHBOR_FEATURES = 3  # [queue, phase, time_since_change] per neighbor slot


class SumoMultiAgentEnv(ParallelEnv):
    metadata = {'render_modes': ['human', 'rgb_array'], "name": "sumo_marl_v0"}

    def __init__(self, net_file="map.net.xml", route_file="routes.rou.xml",
                 target_tls=None, use_gui=False, sim_max_time=3600,
                 reward_mode="local", reward_alpha=0.5,
                 max_neighbors=None, label=None, seed=None,
                 tripinfo_file=None):
        super().__init__()
        self.net_file = net_file

        # Phase G: when set, SUMO writes a per-vehicle tripinfo XML for the
        # episode (travel time, stop count, time loss). Opt-in and off during
        # training - it costs one file write per episode and is only needed by
        # the evaluation scripts. See traffic_metrics.py.
        self.tripinfo_file = tripinfo_file

        # Support multiple route files separated by comma (e.g. for different scenarios)
        self.route_files = route_file.split(',') if isinstance(route_file, str) else list(route_file)

        self.use_gui = use_gui
        self.sim_max_time = sim_max_time
        self.render_mode = None

        assert reward_mode in ("local", "team", "mixed"), \
            "reward_mode must be 'local', 'team', or 'mixed'"
        self.reward_mode = reward_mode
        self.reward_alpha = reward_alpha  # mixed = (1-alpha)*local + alpha*team

        # Own traci connection label so this instance can run alongside other
        # SumoMultiAgentEnv instances (in-process or across processes) without
        # clobbering each other's simulation state.
        self.label = label or _next_label()

        # Local RNG (not the global `random` module) so multiple env instances
        # don't share/perturb each other's random stream.
        self._rng = random.Random(seed)

        # Configurable timing constants
        self.yellow_duration = 5   # seconds for yellow clearance
        self.min_green = 10        # minimum green time per decision step
        self.max_green = 60        # force switch after this many seconds of green
        # Every decision step now advances the simulation by exactly this many
        # seconds, whether or not any agent switched phase this step. The old
        # code only ran the yellow sub-phase when >=1 agent switched, so the
        # wall-clock length of a "step" varied with the joint action - which
        # corrupts a centralized critic's value function (it can't tell how
        # much simulated time actually elapsed) and creates fake coupling
        # between agents' decisions. See Phase 0.2 in the refactor notes.
        self.decision_interval = self.yellow_duration + self.min_green

        # Parse network topology with sumolib (for neighbor discovery)
        net = sumolib.net.readNet(self.net_file)

        # 1. Start SUMO to parse traffic lights and lanes
        sumo_binary = sumolib.checkBinary('sumo')
        selected_route_init = self.route_files[0]
        traci.start([sumo_binary, "-n", self.net_file, "-r", selected_route_init,
                     "--no-step-log", "true", "-W", "true", "--ignore-route-errors", "true"],
                    label=self.label)
        self.conn = traci.getConnection(self.label)

        # Dynamically find all traffic lights if not specified
        if target_tls is None:
            self.target_tls = [tl.getID() for tl in net.getTrafficLights()]
        else:
            self.target_tls = target_tls

        # Sorted so agent order (and therefore state() layout) is deterministic
        # across runs/processes, not dependent on SUMO's/sumolib's internal order.
        self.agents = sorted(self.target_tls)
        self.possible_agents = self.agents[:]

        self.tls_phases = {}
        self.tls_lanes = {}           # Incoming lanes (for observation + reward)
        self.tls_outgoing_lanes = {}  # Outgoing lanes (for pressure-based reward)

        # 2. Parse phases and lanes for each target traffic light
        for tls_id in self.agents:
            logic = self.conn.trafficlight.getAllProgramLogics(tls_id)[0]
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
            controlled_links = self.conn.trafficlight.getControlledLinks(tls_id)
            incoming_lanes = set()
            outgoing_lanes = set()
            for link in controlled_links:
                if link:
                    incoming_lanes.add(link[0][0])
                    outgoing_lanes.add(link[0][1])
            # MUST be sorted, for the same reason self.tls_neighbors is below:
            # list(set_of_strings) iterates in hash order, and Python
            # randomizes string hashing per process (PYTHONHASHSEED). Without
            # sorting, every process gets a DIFFERENT lane order, so
            # _compute_observation() feeds the policy its queue-length
            # features permuted differently in each run - training used one
            # arbitrary permutation, evaluation another, and results were
            # irreproducible across processes.
            self.tls_lanes[tls_id] = sorted(incoming_lanes)
            self.tls_outgoing_lanes[tls_id] = sorted(outgoing_lanes)

        # 3. Build neighbor adjacency map using network topology
        #    Two TLS are neighbors if connected via a direct edge
        tls_node_ids = set(self.target_tls)
        self.tls_neighbors = {tls_id: [] for tls_id in self.agents}

        for tls_id in self.agents:
            neighbors = set()
            try:
                node = net.getNode(tls_id)
                if node is not None:
                    for edge in node.getOutgoing():
                        to_id = edge.getToNode().getID()
                        if to_id in tls_node_ids and to_id != tls_id:
                            neighbors.add(to_id)
                    for edge in node.getIncoming():
                        from_id = edge.getFromNode().getID()
                        if from_id in tls_node_ids and from_id != tls_id:
                            neighbors.add(from_id)
            except Exception:
                pass  # If node not found, neighbor list stays empty
            # Sorted so the per-neighbor feature slots below are in a fixed,
            # reproducible order (Phase 0.3) - required for a fixed-size
            # observation and for a learned policy to associate a given slot
            # with a consistent physical neighbor.
            self.tls_neighbors[tls_id] = sorted(neighbors)

        self.conn.close()

        # Fixed-size padding targets, computed once so obs/state shapes never
        # change across resets or scenarios.
        self.max_own_lanes = max((len(v) for v in self.tls_lanes.values()), default=0)
        self.max_neighbors = (max_neighbors if max_neighbors is not None
                               else max((len(v) for v in self.tls_neighbors.values()), default=0))

        # Observation = own queue lengths (zero-padded to max_own_lanes so
        # EVERY agent has an identically-shaped observation - required for a
        # parameter-shared policy net without relying on SuperSuit's
        # pad_observations_v0; that wrapper still works fine on top of this,
        # it just becomes a no-op) + own phase + own time-since-change
        #             + max_neighbors * [queue, phase, time_since_change] (Phase 0.3)
        self.max_obs_dim = self.max_own_lanes + 2 + self.max_neighbors * NEIGHBOR_FEATURES
        self.observation_spaces = {
            tls_id: gym.spaces.Box(
                low=0.0, high=10.0,
                shape=(self.max_obs_dim,),
                dtype=np.float32
            )
            for tls_id in self.possible_agents
        }

        # Action Space = 0 (Extend Current Green Phase) or 1 (Switch to Next Green Phase)
        self.action_spaces = {
            tls_id: gym.spaces.Discrete(2)
            for tls_id in self.possible_agents
        }

        # Global state for a centralized critic (CTDE / MAPPO, Phase 0.1).
        # Fixed-size regardless of episode: each agent gets a
        # (max_own_lanes + 2) slot, in self.possible_agents order, followed by
        # a one-hot over which route file (scenario) this episode is using.
        self._per_agent_state_dim = self.max_own_lanes + 2
        self.state_space = gym.spaces.Box(
            low=0.0, high=10.0,
            shape=(len(self.possible_agents) * self._per_agent_state_dim + len(self.route_files),),
            dtype=np.float32
        )

        self.last_measure = {}
        self._current_route_idx = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        options = options or {}

        if hasattr(self, 'conn'):
            try:
                self.conn.close()
            except Exception:
                pass

        # Deterministic scenario selection (Phase 0.6): pass options={"route_idx": i}
        # or options={"route_file": "routes_morning.rou.xml"} for reproducible eval;
        # otherwise a scenario is drawn from this env's own RNG (reproducible if
        # this env was constructed with `seed=`).
        if "route_idx" in options:
            self._current_route_idx = options["route_idx"]
        elif "route_file" in options:
            self._current_route_idx = self.route_files.index(options["route_file"])
        else:
            self._current_route_idx = self._rng.randrange(len(self.route_files))
        selected_route = self.route_files[self._current_route_idx]

        sumo_binary = sumolib.checkBinary('sumo-gui') if self.use_gui else sumolib.checkBinary('sumo')
        sumo_seed = self._rng.randint(0, 2**31 - 1)
        sumo_cmd = [
            sumo_binary,
            "-n", self.net_file,
            "-r", selected_route,
            "--no-step-log", "true",
            "-W", "true",
            "--ignore-route-errors", "true",
            "--time-to-teleport", "300",
            "--seed", str(sumo_seed)
        ]

        if self.tripinfo_file:
            # write-unfinished is essential for a FAIR comparison: without it,
            # vehicles still stuck in the network when the episode ends are
            # simply absent from the file, so a policy that gridlocks traffic
            # gets scored only on the lucky vehicles that escaped and looks
            # BETTER than one that cleared everything. Survivorship bias.
            sumo_cmd += ["--tripinfo-output", self.tripinfo_file,
                         "--tripinfo-output.write-unfinished", "true"]

        traci.start(sumo_cmd, label=self.label)
        self.conn = traci.getConnection(self.label)

        self.agents = self.possible_agents[:]
        self.sim_step = 0

        for agent in self.agents:
            self.last_measure[agent] = {"total_waiting": 0.0}
            self.tls_phases[agent]['current_green_idx'] = 0
            self.tls_phases[agent]['time_since_last_change'] = 0

        observations = {agent: self._compute_observation(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        return observations, infos

    def state(self):
        """Global state for a centralized critic (CTDE training only - never
        fed to the decentralized actors). Fixed layout: self.possible_agents
        order, each agent padded to max_own_lanes, followed by a scenario
        one-hot. Call after reset()/step(), while self.conn is live."""
        chunks = []
        for agent in self.possible_agents:
            queues = [self.conn.lane.getLastStepHaltingNumber(lane) / 20.0
                      for lane in self.tls_lanes[agent]]
            pad = self.max_own_lanes - len(queues)
            queues = queues + [0.0] * pad
            n_green = max(1.0, float(len(self.tls_phases[agent]['green_indices'])))
            phase = self.tls_phases[agent]['current_green_idx'] / n_green
            time_since = min(1.0, self.tls_phases[agent]['time_since_last_change'] / float(self.max_green))
            chunks.append(np.array(queues + [phase, time_since], dtype=np.float32))

        scenario_onehot = np.zeros(len(self.route_files), dtype=np.float32)
        scenario_onehot[self._current_route_idx] = 1.0
        chunks.append(scenario_onehot)

        return np.concatenate(chunks)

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
                    self.conn.trafficlight.setPhase(agent, yellow_idx)

                pending_green_phases[agent] = next_sumo_phase
                self.tls_phases[agent]['current_green_idx'] = next_green_idx
                self.tls_phases[agent]['time_since_last_change'] = 0
            # Note: time_since_last_change for extending agents is updated AFTER yellow is determined

        # =====================================================
        # 2. Yellow Clearance (SUMO native phases only)
        #    Always runs for yellow_duration seconds, regardless of whether
        #    any agent switched this step, so 1 decision step = a constant
        #    amount of simulated time (Phase 0.2 fix - see __init__ comment).
        #    Non-switching agents are simply not in a yellow phase and
        #    continue their green normally through this sub-phase.
        # =====================================================
        self.step_teleports = 0

        for _ in range(self.yellow_duration):
            self.conn.simulationStep()
            self.sim_step += 1
            self.step_teleports += self.conn.simulation.getStartingTeleportNumber()

        # =====================================================
        # 3. Apply New Green Phases directly
        #    Using setProgram + setPhase keeps TLS in its
        #    native program - no risk of "online" mode lockup
        # =====================================================
        for agent, next_sumo_phase in pending_green_phases.items():
            program_id = self.tls_phases[agent]['program_id']
            self.conn.trafficlight.setProgram(agent, program_id)
            self.conn.trafficlight.setPhase(agent, next_sumo_phase)

        # =====================================================
        # 4. Update time tracking for NON-switching agents
        #    Every agent advances by the same constant decision_interval.
        # =====================================================
        for agent in self.agents:
            if agent not in pending_green_phases:
                self.tls_phases[agent]['time_since_last_change'] += self.decision_interval

        # =====================================================
        # 5. Simulate Main Green Phase (minimum green time)
        # =====================================================
        is_done = False
        try:
            for _ in range(self.min_green):
                self.conn.simulationStep()
                self.sim_step += 1
                self.step_teleports += self.conn.simulation.getStartingTeleportNumber()

                if self.conn.simulation.getMinExpectedNumber() <= 0:
                    is_done = True
                    break
        except traci.exceptions.FatalTraCIError:
            is_done = True

        if self.sim_step >= self.sim_max_time:
            is_done = True

        # =====================================================
        # 6. Compute Observations, Rewards, Dones
        # =====================================================
        local_rewards = {}
        for agent in self.agents:
            try:
                local_rewards[agent] = self._compute_local_reward(agent)
            except traci.exceptions.FatalTraCIError:
                local_rewards[agent] = 0.0
                is_done = True

        # Team reward = mean local reward across the network this step.
        # Used as-is for reward_mode="team" (required for value-decomposition
        # methods like VDN/QMIX, Phase 2), or blended with local for "mixed"
        # (Phase 0.4 - alpha is an ablation knob, not fixed by the env).
        team_reward = float(np.mean(list(local_rewards.values()))) if local_rewards else 0.0

        observations = {}
        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}

        for agent in self.agents:
            try:
                obs = self._compute_observation(agent)
            except traci.exceptions.FatalTraCIError:
                obs = np.zeros(self.observation_space(agent).shape, dtype=np.float32)
                is_done = True

            if self.reward_mode == "local":
                reward = local_rewards[agent]
            elif self.reward_mode == "team":
                reward = team_reward
            else:  # mixed
                reward = (1.0 - self.reward_alpha) * local_rewards[agent] + self.reward_alpha * team_reward

            observations[agent] = obs
            rewards[agent] = reward
            terminations[agent] = is_done
            truncations[agent] = False
            infos[agent] = {}

        if is_done:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _compute_observation(self, agent):
        """State: [own queue_lane_1..N (zero-padded to max_own_lanes), own_phase,
        own_time_since_change, neighbor_1[queue, phase, time_since_change], ...,
        neighbor_k[...]] (k = self.max_neighbors, zero-padded for agents with
        fewer neighbors). Every agent's observation has the same total length
        (self.max_obs_dim) so a parameter-shared policy can consume any
        agent's observation directly."""
        # Own queue lengths (normalized by 20), zero-padded to max_own_lanes
        queue_lengths = [self.conn.lane.getLastStepHaltingNumber(lane) / 20.0
                          for lane in self.tls_lanes[agent]]
        queue_lengths += [0.0] * (self.max_own_lanes - len(queue_lengths))

        # Current phase (normalized 0-1)
        n_green = max(1.0, float(len(self.tls_phases[agent]['green_indices'])))
        current_phase = self.tls_phases[agent]['current_green_idx'] / n_green
        time_since_change = min(1.0, self.tls_phases[agent]['time_since_last_change'] / float(self.max_green))

        # Per-neighbor features (Phase 0.3): each neighbor contributes its own
        # normalized queue, phase, and time-since-change, in a fixed slot
        # (self.tls_neighbors[agent] is pre-sorted in __init__) so the policy
        # can learn to associate a given input slot with a specific physical
        # neighbor rather than an order-independent aggregate.
        neighbor_feats = []
        for neighbor_id in self.tls_neighbors[agent]:
            try:
                n_lanes = self.tls_lanes[neighbor_id]
                n_queue = (sum(self.conn.lane.getLastStepHaltingNumber(l) for l in n_lanes)
                           / (20.0 * max(1, len(n_lanes))))
                n_green_count = max(1.0, float(len(self.tls_phases[neighbor_id]['green_indices'])))
                n_phase = self.tls_phases[neighbor_id]['current_green_idx'] / n_green_count
                n_time = min(1.0, self.tls_phases[neighbor_id]['time_since_last_change'] / float(self.max_green))
                neighbor_feats.extend([n_queue, n_phase, n_time])
            except traci.exceptions.TraCIException:
                neighbor_feats.extend([0.0, 0.0, 0.0])

        pad = (self.max_neighbors - len(self.tls_neighbors[agent])) * NEIGHBOR_FEATURES
        neighbor_feats.extend([0.0] * pad)

        obs = np.array(queue_lengths + [current_phase, time_since_change] + neighbor_feats, dtype=np.float32)
        return obs

    def _compute_local_reward(self, agent):
        """Reward: Presslight (delta waiting) + queue penalty + starvation
        penalty + pressure penalty + teleport penalty. Unchanged from the
        original per-agent reward - this is `reward_mode="local"`."""
        current_waiting = 0
        max_lane_waiting = 0

        for lane in self.tls_lanes[agent]:
            lane_wait = self.conn.lane.getWaitingTime(lane)
            current_waiting += lane_wait
            if lane_wait > max_lane_waiting:
                max_lane_waiting = lane_wait

        # 1. Base Reward: negative change in total waiting time (Presslight concept)
        base_reward = self.last_measure[agent]["total_waiting"] - current_waiting

        # 2. Queue penalty: penalize for total halting vehicles
        queue_penalty = sum(self.conn.lane.getLastStepHaltingNumber(lane) for lane in self.tls_lanes[agent])

        # 3. Starvation penalty: exponential if any single lane waits too long
        starvation_penalty = (max_lane_waiting / 50.0) ** 2

        # 4. Pressure penalty: incoming_vehicles - outgoing_vehicles
        #    High pressure = vehicles piling up, not flowing through = bad
        incoming_vehicles = sum(self.conn.lane.getLastStepVehicleNumber(lane) for lane in self.tls_lanes[agent])
        outgoing_vehicles = sum(self.conn.lane.getLastStepVehicleNumber(lane)
                                 for lane in self.tls_outgoing_lanes.get(agent, []))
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
        if hasattr(self, 'conn'):
            try:
                self.conn.close()
            except Exception:
                pass

    def __getstate__(self):
        # SuperSuit's concat_vec_envs_v1 (used by train_sb3.py) cloudpickles
        # the env instance even for a single-process/single-copy vectorized
        # env, to hand out independent copies. self.conn (a live or closed
        # traci Connection) holds a threading.Lock internally and can never
        # be pickled - drop it here; __setstate__ below gives the restored
        # copy a fresh label, and the next reset() opens its own connection.
        state = self.__dict__.copy()
        state.pop('conn', None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.label = _next_label()

def env_creator(config):
    return SumoMultiAgentEnv(**config)
