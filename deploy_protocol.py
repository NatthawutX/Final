"""
Wire format and observation assembly for the distributed controller.

The point of the distributed deployment is that no process ever sees the whole
network, so this module is deliberately the ONLY place that knows how the 13
observation floats are built - and it builds them from raw field quantities
(vehicle counts, a phase index, seconds) rather than from anything sumo_env
computed. An intersection controller in the field would receive exactly these
raw numbers from its detectors and its own cabinet, so if this file needed
sumo_env to produce an observation, the deployment claim would be false.

`build_observation` must stay numerically identical to
sumo_env.SumoMultiAgentEnv._compute_observation - deploy_check.py asserts it
element-wise against a live env, because a silent drift here would show up only
as slightly worse traffic, which is indistinguishable from noise.

Two transports, chosen to mirror what they stand for:

  bridge <-> agent   TCP, newline-delimited JSON
                     This is the cable inside the signal cabinet: the detector
                     feed and the phase request. It has to be reliable.

  agent <-> agent    UDP, one datagram per message
                     This is inter-junction telemetry over whatever link the
                     city has. It is allowed to be lost, late or out of order,
                     and the controller has to cope - which is the whole point
                     of the robustness experiments.
"""
import json

# Must match sumo_env's constants. Repeated here rather than imported because
# a field controller has no sumo_env to import from; deploy_check.py asserts
# they still agree.
QUEUE_NORM = 20.0        # vehicles per lane that count as "full"
MAX_GREEN = 60.0         # seconds, the forced-switch cap used to scale time
NEIGHBOR_FEATURES = 3    # [avg queue, phase, time since change]

# Cyclic action space only. Under phase selection the action is a phase index,
# so "0" means "show phase 0", not "extend" - use hold_action() for anything
# that has to mean "keep the current green" in either space.
ACTION_EXTEND = 0
ACTION_SWITCH = 1


def hold_action(action_mode, phase_idx):
    """The action that keeps the current green, in either action space.

    This is the fallback a cabinet uses when its controller goes silent. In
    the cyclic space it is 0; under phase selection it is the index of the
    phase already showing. Sending 0 there instead would make a dead junction
    jump to phase 0 every step - not a fixed-time controller at all, and not
    the degraded mode whose cost is measured in the results.
    """
    return ACTION_EXTEND if action_mode == "cyclic" else int(phase_idx)


def describe_action(action_mode, action, phase_idx):
    """Human-readable form for logs and the monitoring view."""
    if action is None:
        return "-"
    if action_mode == "cyclic":
        return "switch" if action == ACTION_SWITCH else "extend"
    return "hold" if int(action) == int(phase_idx) else f"-> phase {int(action)}"


# ---------------------------------------------------------------------------
# Observation assembly
# ---------------------------------------------------------------------------

def own_features(queues, phase_idx, n_green, time_since, max_own_lanes):
    """The 7 numbers an intersection can compute with no outside help at all.

    queues: halting-vehicle count per incoming lane, IN SORTED LANE-ID ORDER.
    That order is not geographic and carries no meaning - it only has to be
    the same order every time, which is why sumo_env sorts it and why the
    topology file freezes it. Getting it wrong permutes the policy's inputs
    and is invisible except as degraded traffic.
    """
    feats = [q / QUEUE_NORM for q in queues[:max_own_lanes]]
    feats += [0.0] * (max_own_lanes - len(feats))
    feats.append(phase_idx / max(1.0, float(n_green)))
    feats.append(min(1.0, time_since / MAX_GREEN))
    return feats


def neighbor_features(avg_queue, phase_idx, n_green, time_since):
    """The 3 numbers one intersection broadcasts about itself to its neighbours.

    avg_queue is per-lane, so a 3-lane and a 5-lane junction report comparable
    congestion. This is the entire payload of inter-junction communication:
    three floats, once per decision, to at most two peers.
    """
    return [avg_queue / QUEUE_NORM,
            phase_idx / max(1.0, float(n_green)),
            min(1.0, time_since / MAX_GREEN)]


def build_observation(own, neighbor_reports, neighbor_order, max_own_lanes, max_neighbors):
    """Assemble the full vector the policy consumes.

    neighbor_order fixes which slot belongs to which neighbour - slot 0 is
    always the same physical junction, because the policy learned it that way.
    A neighbour with no usable report contributes zeros, which the policy reads
    as "empty and just switched". That is a wrong reading rather than a missing
    one, and there is no way to say "unknown" instead: the vector is 13 floats
    wide and adding a validity flag would make it 14, which the trained
    networks cannot accept. The cost of that compromise is measured directly
    in the message-loss experiment.
    """
    obs = list(own)
    for tls in neighbor_order[:max_neighbors]:
        report = neighbor_reports.get(tls)
        obs.extend(report if report else [0.0] * NEIGHBOR_FEATURES)
    obs += [0.0] * ((max_neighbors - len(neighbor_order)) * NEIGHBOR_FEATURES)
    return obs


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def observe_msg(step, tls, queues, phase_idx, n_green, time_since, sim_time):
    """bridge -> agent. Raw field readings only, nothing pre-normalized."""
    return {"type": "observe", "step": step, "tls": tls, "queues": list(queues),
            "phase": phase_idx, "n_green": n_green, "time_since": time_since,
            "sim_time": sim_time}


def action_msg(step, tls, action, neighbor_status=None, decide_ms=None, probs=None):
    """agent -> bridge. The entire control authority of the policy: one integer,
    0/1 in the cyclic action space or a green-phase index under phase selection.

    neighbor_status and probs ride along purely so the monitoring view can show
    which controllers are flying blind and how sure each policy is. They are
    telemetry, not part of any decision - the bridge never reads them back into
    the simulation.
    """
    return {"type": "action", "step": step, "tls": tls, "action": int(action),
            "neighbor_status": neighbor_status or {}, "decide_ms": decide_ms,
            "probs": probs}


def hello_msg(tls, pid, udp_port):
    """agent -> bridge, once at startup. The pid lets the dashboard kill this
    controller for the fault-tolerance demonstration."""
    return {"type": "hello", "tls": tls, "pid": pid, "udp_port": udp_port}


def state_msg(step, tls, avg_queue, phase_idx, n_green, time_since):
    """agent -> neighbouring agents, over UDP. Three floats plus routing."""
    return {"type": "state", "step": step, "tls": tls, "avg_queue": avg_queue,
            "phase": phase_idx, "n_green": n_green, "time_since": time_since}


def encode(msg):
    """Newline-delimited JSON: readable in a packet capture, and the volume
    (a few hundred bytes per junction per 15 simulated seconds) makes a binary
    format pointless."""
    return (json.dumps(msg) + "\n").encode("utf-8")


def decode(raw):
    return json.loads(raw.decode("utf-8"))


class LineReader:
    """Reassembles newline-delimited JSON from a TCP stream.

    TCP is a byte stream, not a message stream: one recv() can return half a
    message or three of them. Every socket that carries these messages needs
    this, and getting it wrong produces intermittent JSON errors under load
    that look like a protocol bug.
    """

    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def read(self):
        """Blocks until one complete message arrives; None if the peer closed."""
        while b"\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return decode(line)
