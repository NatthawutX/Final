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
from traci import constants as tc
import sumolib

_label_counter = 0

def _next_label():
    """Unique traci connection label, so multiple env instances (same process
    or not) never collide - required for parallel SUMO instances (Phase 0.5)."""
    global _label_counter
    _label_counter += 1
    return f"sumo_env_{os.getpid()}_{_label_counter}"


NEIGHBOR_FEATURES = 3  # [queue, phase, time_since_change] per neighbor slot

# --- Reward weights (see _compute_local_reward) -----------------------------
# Set from measured per-episode magnitudes (diag_reward_terms.py, morning/seed
# 10001, summed per agent over 240 steps) so that no single term can dominate
# the way the old starvation term did at 98% of the signal. Reference episode
# sums for the always-switch controller, and the contribution each weight then
# gives it: waiting 309,924 -> 310; queue 6,543 -> 262; worst-lane average wait
# 6,733 -> 269; pressure 6,706 -> 134; switching 32,760 -> 262. Comparable, with
# delay slightly leading - and switching now costs ~21% of the total, which is
# the pressure that removes the "advance every step" degenerate optimum.
REWARD_W_WAIT = 1.0 / 1000.0
REWARD_W_QUEUE = 1.0 / 25.0
REWARD_W_FAIRNESS = 1.0 / 25.0
REWARD_W_PRESSURE = 1.0 / 50.0
REWARD_W_SWITCH = 1.0 / 125.0

# Stop-count term, term 7 in _compute_local_reward. DEFAULT 0.0 ON PURPOSE:
# with the weight at zero the reward is bit-identical to the pre-2026-09-22
# function, so every model and number in the current result set stays
# reproducible. Pass reward_w_stops=... through env_creator to switch it on.
#
# It exists because the queue term charges for vehicles that ARE standing but
# nothing charges for BRINGING a vehicle to a halt, so a controller is free to
# trade three short stops for one long one - which is exactly what the learned
# policies did, and why they lose to a plain fast cycle on corridor stops while
# winning on waiting time. On the cars-only demand the corridor still loses 98 s
# per vehicle (31% of its travel time) to stopping at six signals in a row, and
# that is the delay a green wave removes.
REWARD_W_STOPS = 0.0

# --- Reward profiles --------------------------------------------------------
# "v1" is the set of weights above: what every model up to and including the
# 2026-09-21 result set was trained on. Kept byte-exact so those runs stay
# reproducible; it is still the default.
#
# "v2" recalibrates for the cars-only demand and adds the stop term. The v1
# weights were fitted to measured magnitudes on the motorcycle-era counts, and
# the cars-only survey broke that balance completely, because the terms do not
# scale with demand the same way. Measured per-agent episode sums for
# always-switch (morning, seed 10001), v1 weights, then v2:
#
#     term        raw     v1 share   v2 share
#     wait      8784.0       6.4%      25.1%
#     queue      522.3      15.3%      15.3%
#     fairness  1853.7      54.3%      15.1%
#     pressure   596.5       8.7%       9.9%
#     switch    2611.5      15.3%      19.9%
#     stops      271.2         -       15.3%
#
# Waiting time is a SUM over vehicles, so it fell 35x when demand fell ~3x;
# fairness is a per-vehicle RATIO on the worst lane, so it only fell 3.6x and
# ended up as 54% of the signal. Under v1 the agents are mostly being told
# "never let one approach's average wait grow", which a fast cycle already
# does - so the reward was rewarding the always-switch behaviour the runs
# converged to, and total delay was only 6.4% of what they optimized.
REWARD_PROFILES = {
    "v1": {"wait": REWARD_W_WAIT, "queue": REWARD_W_QUEUE,
           "fairness": REWARD_W_FAIRNESS, "pressure": REWARD_W_PRESSURE,
           "switch": REWARD_W_SWITCH, "stops": REWARD_W_STOPS},
    "v2": {"wait": 1.0 / 256.0, "queue": 1.0 / 25.0,
           "fairness": 1.0 / 90.0, "pressure": 1.0 / 44.0,
           "switch": 1.0 / 96.0, "stops": 1.0 / 13.0},
}
# A green phase that the policy has not selected for this long pre-empts the
# policy's choice. Only relevant in action_mode="phase": the cyclic action
# space guaranteed every approach was served once per cycle, and free phase
# selection removes that guarantee, so an approach with light demand could be
# held at red indefinitely. 180 s is an ordinary maximum-red figure; the
# override is counted in info so its frequency can be reported rather than
# hidden.
MAX_PHASE_STARVE = 180.0

REWARD_TELEPORT_PENALTY = 5.0
REWARD_STARVE_THRESHOLD = 100.0  # seconds of average per-vehicle wait

# Remaining duration given to every phase the env sets (see own_light). Far
# longer than an episode, so SUMO's static program in map.net.xml (30 s green,
# 3 s yellow) can never advance a light on its own.
HOLD_PHASE_S = 1e6


class SumoMultiAgentEnv(ParallelEnv):
    metadata = {'render_modes': ['human', 'rgb_array'], "name": "sumo_marl_v0"}

    def __init__(self, net_file="map.net.xml", route_file="routes.rou.xml",
                 target_tls=None, use_gui=False, sim_max_time=3600,
                 reward_mode="local", reward_alpha=0.5,
                 max_neighbors=None, label=None, seed=None,
                 tripinfo_file=None, reward_profile="v1", reward_w_stops=None,
                 action_mode="cyclic", extra_sumo_args=None, own_light=True):
        super().__init__()
        self.net_file = net_file
        # True (default since 2026-10-04): the env owns the light. Every phase
        # it sets - the first green at reset, each yellow, each green - is
        # given HOLD_PHASE_S of remaining duration, so the light shows exactly
        # what the env believes and a yellow lasts the env's 5 s.
        # False: the old behaviour every result before 2026-10-04 was measured
        # with. setPhase alone left SUMO's static program running underneath:
        # a green held past 30 s was advanced by SUMO while the env still
        # believed the old phase, and each 5 s "yellow" was 3 s of yellow plus
        # 2 s of the program's next green. Kept only to reproduce those CSVs.
        self.own_light = own_light

        # Reward weights. "v1" is the default and is byte-identical to the
        # reward every model up to 2026-09-21 was trained on; see
        # REWARD_PROFILES. reward_w_stops overrides just the stop weight, so
        # "v1 plus stops" can be run without also changing the other five.
        if reward_profile not in REWARD_PROFILES:
            raise ValueError(f"reward_profile must be one of "
                             f"{sorted(REWARD_PROFILES)}, got {reward_profile!r}")
        # "cyclic"  - Discrete(2), 0 = extend / 1 = advance to the NEXT green
        #             phase in the light's own order. The original action space;
        #             every model up to 2026-09-22 was trained on it and it is
        #             still the default so those checkpoints keep loading.
        # "phase"   - Discrete(max green phases), the action IS the green phase
        #             to show. Lets a controller skip an approach with no
        #             traffic, which the cyclic space cannot express: measured
        #             on this network, 55.3% of decisions show green to a phase
        #             with no vehicles on it at all, and 32.7% do so while
        #             another phase has a queue. Both the learned policies and
        #             always-switch score the same there, because the action
        #             space, not the policy, is what forbids skipping.
        if action_mode not in ("cyclic", "phase"):
            raise ValueError(f"action_mode must be 'cyclic' or 'phase', got {action_mode!r}")
        self.action_mode = action_mode
        self.reward_profile = reward_profile
        self.rw = dict(REWARD_PROFILES[reward_profile])
        if reward_w_stops is not None:
            self.rw["stops"] = float(reward_w_stops)
        # the per-second stop sampling is only set up when the term is live
        self.reward_w_stops = self.rw["stops"]

        # Phase G: when set, SUMO writes a per-vehicle tripinfo XML for the
        # episode (travel time, stop count, time loss). Opt-in and off during
        # training - it costs one file write per episode and is only needed by
        # the evaluation scripts. See traffic_metrics.py.
        self.tripinfo_file = tripinfo_file

        # Support multiple route files separated by comma (e.g. for different scenarios)
        self.route_files = route_file.split(',') if isinstance(route_file, str) else list(route_file)

        self.use_gui = use_gui
        # Appended verbatim to the SUMO command line. Only the viewer uses it
        # (GUI delay, view settings); empty by default, so every training and
        # evaluation run starts SUMO with exactly the command it always had.
        self.extra_sumo_args = list(extra_sumo_args or [])
        # Optional detector model for robustness tests: fn(lane, true_halting)
        # -> the count the lane's detector reports. It only touches what the
        # POLICY sees (_compute_observation), never the simulation, the reward
        # or the global state. None = perfect detectors, the exact old path.
        self.sensor_model = None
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
        # green phase index -> [(incoming lane, outgoing lane), ...], for the
        # non-RL reference controllers. See where it is filled below.
        self.tls_phase_links = {}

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
                # seconds since each green phase was last shown; reset() sets it
                # per episode, kept here so the key exists before the first reset
                'time_since_served': [0.0] * len(green_phases),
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

            # Which (incoming, outgoing) movements each GREEN phase actually
            # serves. Not used by the env itself - it exists so the non-RL
            # reference controllers (max-pressure, SOTL in compare_algorithms)
            # can be written against the same phase definitions the env drives,
            # instead of re-deriving them and drifting out of sync.
            #
            # Two traps here, both hit during development:
            #  * getControlledLinks() DROPS trailing unconnected signal indices,
            #    so it can be SHORTER than phase.state (8 vs 9 on 257178148).
            #  * it also contains empty tuples for unconnected indices in the
            #    middle of the list (indices 2 and 5 on that same junction).
            # Indexing state[i] -> controlled_links[i] without guarding both
            # reads the wrong movement silently, which is exactly the class of
            # bug the lane-order sort above exists to prevent.
            phase_links = {}
            n_idx = len(controlled_links)
            for green_idx in green_phases:
                state = phases[green_idx].state
                movements = []
                for i in range(min(len(state), n_idx)):
                    if state[i] in "Gg" and controlled_links[i]:
                        movements.append((controlled_links[i][0][0],
                                          controlled_links[i][0][1]))
                assert movements, (
                    f"{tls_id} green phase {green_idx} ('{state}') mapped to no "
                    f"movement; phase/link indexing is wrong")
                phase_links[green_idx] = movements
            self.tls_phase_links[tls_id] = phase_links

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

        # Junctions here have 3 or 4 green phases. In "phase" mode the action
        # space is sized to the maximum so every agent shares one Discrete(n),
        # which keeps the batched action tensors in the trainers rectangular;
        # the surplus actions at a 3-phase junction are masked out in the
        # policy (see action_mask_matrix) rather than clamped, so they can
        # never be sampled and never appear in a log-prob or an entropy term.
        self.n_green_phases = {
            tls_id: len(self.tls_phases[tls_id]['green_indices'])
            for tls_id in self.possible_agents
        }
        self.max_green_phases = max(self.n_green_phases.values())
        n_actions = 2 if self.action_mode == "cyclic" else self.max_green_phases
        self.action_spaces = {
            tls_id: gym.spaces.Discrete(n_actions)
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
        sumo_cmd += self.extra_sumo_args

        traci.start(sumo_cmd, label=self.label)
        self.conn = traci.getConnection(self.label)

        self.agents = self.possible_agents[:]
        self.sim_step = 0
        self._init_stop_tracking()

        for agent in self.agents:
            self.last_measure[agent] = {"total_waiting": 0.0}
            self.tls_phases[agent]['current_green_idx'] = 0
            self.tls_phases[agent]['time_since_last_change'] = 0
            self.tls_phases[agent]['time_since_served'] = [
                0.0] * len(self.tls_phases[agent]['green_indices'])
            if self.own_light:
                # SUMO starts the program at phase 0 with its 30 s duration;
                # pin the light to the green the env believes it is showing.
                self._set_light(agent, self.tls_phases[agent]['green_indices'][0])

        observations = {agent: self._compute_observation(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

        return observations, infos

    def _set_light(self, agent, sumo_phase):
        """Show `sumo_phase` (an index into the native program) at `agent`.
        With own_light the phase is held until the env sets another one;
        without it SUMO's own phase duration still applies (the old path)."""
        self.conn.trafficlight.setPhase(agent, sumo_phase)
        if self.own_light:
            self.conn.trafficlight.setPhaseDuration(agent, HOLD_PHASE_S)

    def _init_stop_tracking(self):
        """Subscribe every controlled lane to its halting count.

        Sampling stops needs a reading once per simulated second; querying each
        of the ~50 controlled lanes individually would turn one traci round trip
        per second into fifty. A subscription returns them all in the batch that
        simulationStep() already fetches.

        Called from reset() rather than __init__ because subscriptions belong to
        the traci connection, and reset() opens a new one.
        """
        self._stop_lane_agents = {}
        self._prev_halting = {}
        self._stops_this_step = {a: 0.0 for a in self.possible_agents}
        if self.reward_w_stops <= 0.0:
            return  # default configuration: no subscriptions, no per-second work
        for agent in self.possible_agents:
            for lane in self.tls_lanes[agent]:
                self._stop_lane_agents.setdefault(lane, []).append(agent)
        for lane in self._stop_lane_agents:
            self.conn.lane.subscribe(lane, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
            self._prev_halting[lane] = 0

    def _sample_stops(self):
        """Count vehicles that came to a halt during the last simulated second.

        Only the positive part of the change in each lane's halting count is
        taken, so a lane that gains two stopped vehicles and discharges two in
        the same second registers nothing. That undercounts, and the alternative
        - reading every vehicle's speed every second - costs far more traci
        traffic than the term is worth. The bias applies identically to every
        controller being compared, and the quantity actually reported in the
        results is SUMO's own stop count from tripinfo, not this one: this is a
        training signal, not a metric.
        """
        if self.reward_w_stops <= 0.0:
            return
        results = self.conn.lane.getAllSubscriptionResults()
        for lane, agents in self._stop_lane_agents.items():
            sub_res = results.get(lane)
            if not sub_res:
                continue
            now = sub_res.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0)
            gained = now - self._prev_halting[lane]
            self._prev_halting[lane] = now
            if gained > 0:
                for agent in agents:
                    self._stops_this_step[agent] += gained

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
        # Recorded for the switching (lost-time) term in _compute_local_reward.
        # Taken from the applied actions rather than inferred from
        # time_since_last_change, so a forced max_green switch counts too.
        self._switched_this_step = set()
        self._starve_overrides = 0
        for agent, action in actions.items():
            ph = self.tls_phases[agent]
            n_green = len(ph['green_indices'])
            current_green_idx = ph['current_green_idx']

            # Resolve the action to a TARGET green phase index. The two action
            # spaces differ only here; everything below is shared.
            if self.action_mode == "cyclic":
                target_idx = ((current_green_idx + 1) % n_green) if action == 1 else current_green_idx
            else:
                # The action is the phase to show. Masked policies never emit an
                # index a junction does not have, but clamp defensively so a
                # hand-written controller cannot index out of range.
                target_idx = int(action) % n_green

            # Safety net 1: max green. Holding one phase past max_green is never
            # allowed, whatever was asked for.
            if target_idx == current_green_idx and ph['time_since_last_change'] >= self.max_green:
                target_idx = (current_green_idx + 1) % n_green

            # Safety net 2: starvation. The cyclic order used to guarantee that
            # every approach was served once per cycle; free phase selection
            # does not, so a phase nobody chooses could sit at red forever.
            if self.action_mode == "phase" and target_idx == current_green_idx:
                overdue = [i for i in range(n_green)
                           if ph['time_since_served'][i] >= MAX_PHASE_STARVE]
                if overdue:
                    target_idx = max(overdue, key=lambda i: ph['time_since_served'][i])
                    self._starve_overrides += 1

            if target_idx != current_green_idx:
                current_sumo_phase = ph['green_indices'][current_green_idx]
                next_sumo_phase = ph['green_indices'][target_idx]

                # Yellow comes from SUMO's own phase definition for the phase we
                # are LEAVING, so the clearance interval is always the one the
                # network designer wrote for that movement. This is why jumping
                # to an arbitrary phase is safe: never write signal strings by
                # hand, that is what previously locked lights into "online" mode.
                yellow_idx = ph['yellow_dict'].get(current_sumo_phase)
                if yellow_idx is not None:
                    self._set_light(agent, yellow_idx)

                pending_green_phases[agent] = next_sumo_phase
                self._switched_this_step.add(agent)
                ph['current_green_idx'] = target_idx
                ph['time_since_last_change'] = 0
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
        self._stops_this_step = {a: 0.0 for a in self.possible_agents}

        for _ in range(self.yellow_duration):
            self.conn.simulationStep()
            self.sim_step += 1
            self.step_teleports += self.conn.simulation.getStartingTeleportNumber()
            self._sample_stops()

        # =====================================================
        # 3. Apply New Green Phases directly
        #    Using setProgram + setPhase keeps TLS in its
        #    native program - no risk of "online" mode lockup
        # =====================================================
        for agent, next_sumo_phase in pending_green_phases.items():
            program_id = self.tls_phases[agent]['program_id']
            self.conn.trafficlight.setProgram(agent, program_id)
            self._set_light(agent, next_sumo_phase)

        # =====================================================
        # 4. Update time tracking for NON-switching agents
        #    Every agent advances by the same constant decision_interval.
        # =====================================================
        for agent in self.agents:
            if agent not in pending_green_phases:
                self.tls_phases[agent]['time_since_last_change'] += self.decision_interval

        # How long each green phase has gone unserved, for the starvation guard
        # above. Kept for both action modes so the two are measured the same way.
        for agent in self.agents:
            ph = self.tls_phases[agent]
            for i in range(len(ph['green_indices'])):
                if i == ph['current_green_idx']:
                    ph['time_since_served'][i] = 0.0
                else:
                    ph['time_since_served'][i] += self.decision_interval

        # =====================================================
        # 5. Simulate Main Green Phase (minimum green time)
        # =====================================================
        is_done = False
        try:
            for _ in range(self.min_green):
                self.conn.simulationStep()
                self.sim_step += 1
                self.step_teleports += self.conn.simulation.getStartingTeleportNumber()
                self._sample_stops()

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

    def _sensed_halting(self, lane):
        """Halting count on a lane as its detector reports it to a controller."""
        raw = self.conn.lane.getLastStepHaltingNumber(lane)
        return raw if self.sensor_model is None else self.sensor_model(lane, raw)

    def _compute_observation(self, agent):
        """State: [own queue_lane_1..N (zero-padded to max_own_lanes), own_phase,
        own_time_since_change, neighbor_1[queue, phase, time_since_change], ...,
        neighbor_k[...]] (k = self.max_neighbors, zero-padded for agents with
        fewer neighbors). Every agent's observation has the same total length
        (self.max_obs_dim) so a parameter-shared policy can consume any
        agent's observation directly."""
        # Own queue lengths (normalized by 20), zero-padded to max_own_lanes
        queue_lengths = [self._sensed_halting(lane) / 20.0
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
                n_queue = (sum(self._sensed_halting(l) for l in n_lanes)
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
        """Per-agent reward (`reward_mode="local"`): a weighted sum of delay,
        queue, fairness, pressure and switching cost, all as penalties.

        Replaces an earlier formulation that had two defects, both measured
        with diag_reward_terms.py:

        1. Its starvation term used `lane.getWaitingTime()`, which SUMO defines
           as the SUM of waiting times over all vehicles on the lane, not the
           per-vehicle figure the term intended. Squaring that sum made it
           98-99% of the entire reward (e.g. 6983s on one lane -> a penalty of
           19,504 in a single step), drowning out every other term.
        2. Its primary term was a DELTA in waiting time, which telescopes over
           an episode and so contributed only ~0.3% of the total.

        Together those made "advance a phase at every opportunity" the globally
        optimal policy, and three of four SB3 algorithms duly converged onto it
        with zero sensitivity to their observations. The switching term below
        is what removes that degenerate optimum: a phase change burns
        `yellow_duration` seconds in which the intersection serves nobody, and
        every queued vehicle pays for it - the standard lost-time argument from
        traffic engineering, not a coefficient tuned until a preferred model won.
        """
        lanes = self.tls_lanes[agent]
        lane_waits = [self.conn.lane.getWaitingTime(l) for l in lanes]
        veh_counts = [self.conn.lane.getLastStepVehicleNumber(l) for l in lanes]

        # 1. Delay: total vehicle-seconds waiting on this agent's approaches.
        #    Absolute, not a delta, so it does not telescope away.
        total_waiting = sum(lane_waits)

        # 2. Queue: halted vehicles across the approaches.
        queue = sum(self.conn.lane.getLastStepHaltingNumber(l) for l in lanes)

        # 3. Fairness: per-vehicle average wait on the worst-served approach,
        #    so one starved direction is penalized even when the total looks fine.
        worst_avg_wait = max((w / c if c > 0 else 0.0)
                             for w, c in zip(lane_waits, veh_counts)) if lanes else 0.0

        # 4. Pressure: vehicles arriving faster than they leave.
        outgoing = sum(self.conn.lane.getLastStepVehicleNumber(l)
                       for l in self.tls_outgoing_lanes.get(agent, []))
        pressure = max(0, sum(veh_counts) - outgoing)

        # 5. Switching lost time: yellow_duration seconds of dead capacity,
        #    charged against everyone currently queued.
        switch_cost = (self.yellow_duration * queue
                       if agent in getattr(self, "_switched_this_step", ()) else 0.0)

        # 6. Teleport: SUMO removed a gridlocked vehicle while this agent was
        #    starving an approach, so blame this agent.
        teleport_penalty = 0.0
        if self.step_teleports > 0 and worst_avg_wait > REWARD_STARVE_THRESHOLD:
            teleport_penalty = REWARD_TELEPORT_PENALTY * self.step_teleports

        # 7. Stops: vehicles brought to a halt on this agent's approaches
        #    during this decision step. The queue term above charges for
        #    standing still; nothing charged for the act of stopping, so the
        #    policies were free to trade three short stops for one long one.
        #    Weight defaults to 0.0 - see REWARD_W_STOPS.
        new_stops = getattr(self, "_stops_this_step", {}).get(agent, 0.0)

        self.last_measure[agent]["total_waiting"] = total_waiting

        w = self.rw
        return -(w["wait"] * total_waiting
                 + w["queue"] * queue
                 + w["fairness"] * worst_avg_wait
                 + w["pressure"] * pressure
                 + w["switch"] * switch_cost
                 + w["stops"] * new_stops
                 + teleport_penalty)

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def action_mask_matrix(self):
        """(n_agents, n_actions) boolean: which actions each junction really has.

        In "phase" mode the action space is sized to the largest junction (4
        green phases) while some junctions have only 3, so the last action is
        invalid there. The mask is a fixed property of the junction, not of the
        traffic state, which is why it is handed to the model once and baked in
        as a buffer rather than carried through the rollout: masked logits make
        an invalid action unsamplable, so nothing downstream - log-probs,
        entropy, argmax, the mixer - ever sees one.

        Rows follow self.possible_agents order, the same order the agent-id
        one-hot uses.
        """
        n_actions = self.action_spaces[self.possible_agents[0]].n
        mask = np.zeros((len(self.possible_agents), n_actions), dtype=bool)
        for i, agent in enumerate(self.possible_agents):
            valid = n_actions if self.action_mode == "cyclic" else self.n_green_phases[agent]
            mask[i, :valid] = True
        return mask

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
