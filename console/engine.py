"""
The operator console's runtime: the field bridge, plus a person in the loop.

ConsoleBridge is deploy_bridge.Bridge with four additions, all of them confined
to this file so the experiment path (deploy_bridge.py without --console, which
deploy_robustness.py measures) is untouched:

  1. Run lifecycle. The bridge stays up between runs; an operator picks the
     time of day, the demand level, the SUMO seed and the speed, and starts a
     run from the browser. The ten controller processes stay connected.
  2. Pacing. One decision every 15 simulated seconds becomes 15 / speed wall
     seconds, so a person has time to read the screen and act.
  3. Operator control per junction - "ai", "recommend" (the AI proposes, the
     operator confirms or overrides, the AI's answer stands if nobody acts in
     time) and "manual". An operator command is just the action integer the
     controller would have sent, so it goes through sumo_env exactly like a
     policy decision: the junction's own yellow, the 10 s minimum green, the
     60 s maximum green and the 180 s starvation guard all still apply. A
     person cannot produce a two-second green or a phase the junction lacks.
  4. Alerts, an audit log of every command, and a report per run computed
     from SUMO tripinfo with traffic_metrics.summarize_tripinfo - the same
     code that produced the thesis results, so a run with no operator input on
     a reported seed must reproduce the published row, and the report checks it.
"""
import csv
import datetime
import json
import os
import re
import threading
import time

import numpy as np

import deploy_protocol as proto
from deploy_bridge import SCENARIOS, Bridge
from sumo_env import env_creator
from traffic_metrics import parse_tripinfo, summarize_tripinfo

from console.layout import build_layout

SCENARIO_TH = {"morning": "เช้า", "midday": "กลางวัน", "evening": "เย็น"}
# demand level -> route-file suffix and the CSV holding the measured rows for it.
# The fixed-light sets (sumo_env own_light=True, 2026-10-04): the console runs
# that env, so only these rows can be reproduced.
DEMANDS = {"1.0": ("", "results_fix_300k.csv"),
           "1.5": ("_x1.5", "results_demand_fix_x1.5.csv"),
           "1.73": ("_x1.73", "results_demand_fix_x1.73.csv"),
           "2.0": ("_x2", "results_demand_fix_x2.csv")}
REPORTED_SEEDS = range(10001, 10009)
SPEEDS = (0, 0.5, 1, 2, 5, 10)          # 0 = as fast as possible
RUNS_DIR = "console_runs"
RUN_ID = re.compile(r"^\d{8}-\d{6}$")

# Alert thresholds. A lane counts as "full" at 20 halted vehicles in the
# observation scaling; 12 is well before that. 120 s without green is two
# thirds of the 180 s at which sumo_env forces the phase anyway.
QUEUE_ALERT_LANE = 12
STARVE_ALERT_S = 120.0
# A junction an operator controls returns to the AI if that operator's browser
# has not been heard from for this long (closed tab, lost network, walked away).
OWNER_TIMEOUT_S = 30.0
# decisions (15 s each) a condition must be gone before its alert closes
ALERT_GRACE = 3

REPORT_METRICS = [
    ("corridor_travel_time", "เวลาเดินทางบนถนนสายหลัก", "วินาที", 1),
    ("corridor_stops", "จำนวนครั้งที่หยุดบนถนนสายหลัก", "ครั้ง/คัน", 2),
    ("network_total_delay", "ความล่าช้ารวมทั้งเครือข่าย", "ชั่วโมง-คัน", 1),
    ("network_stops", "จำนวนครั้งที่หยุด (ทั้งเครือข่าย)", "ครั้ง/คัน", 2),
    ("throughput", "รถที่ถึงปลายทาง", "คัน", 0),
    ("unfinished", "รถค้างในเครือข่ายตอนจบ", "คัน", 0),
]
REFERENCES = [("ai", None, "AI ล้วน (ผลที่วัดไว้)"),
              ("always", "Always-switch", "สลับไฟทุก 15 วินาที"),
              ("fixed", "Fixed-time", "ไฟตั้งเวลา"),
              ("maxp", "MaxPressure", "Max Pressure")]


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def route_files(demand):
    suffix = DEMANDS[demand][0]
    return ",".join(f"routes_{s}{suffix}.rou.xml" for s in SCENARIOS)


def reference_rows(demand, scenario, seed, methods):
    """{method: {metric: value}} measured on exactly this episode, or {}."""
    path = DEMANDS[demand][1]
    out = {m: {} for m in methods}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in out and row["scenario"] == scenario and int(row["seed"]) == seed:
                out[row["method"]][row["metric"]] = float(row["value"])
    return out


class ConsoleBridge(Bridge):
    def __init__(self, topo, args):
        super().__init__(topo, args)
        self.ai_method = os.path.basename(os.path.dirname(topo["full_model"]))
        self.layout = None
        self.users = None                       # set by the web app
        self.last_seen = {}                     # username -> wall time
        self.start_event = threading.Event()
        self.start_cfg = None
        self.stop_requested = False
        self.run_dir = None
        self.control = {t: {"mode": "ai", "target": None, "pending": None, "owner": None}
                        for t in topo["nodes"]}
        self.alerts = {}                        # (tls, kind) -> alert
        self.audit = []
        os.makedirs(RUNS_DIR, exist_ok=True)
        self.state.update({
            "run": {"active": False, "id": None, "scenario": None, "demand": None,
                    "seed": None, "speed": 1, "paused": False, "sim_max": args.sim_time,
                    "next_decision_at": None, "last_report": self._latest_report(),
                    "started_by": None},
            "alerts": [], "alert_log": [], "audit": [], "running_vehicles": 0,
        })
        for t, node in self.state["nodes"].items():
            node.update(time_since=0, served=[], ai_action=None, probs=None, applied=None,
                        source=None, mode="ai", owner=None, pending=None, target=None,
                        forced=None, operator_steps=0)

    # ------------------------------------------------------------------ audit

    def log(self, user, event, tls=None, detail=""):
        """Every operator action and every system decision that overrides one."""
        role = (self.users.get(user) or {}).get("role", "") if (self.users and user) else ""
        entry = {"wall": _now(), "run": self.state["run"]["id"] or "",
                 "sim_time": round(float(self.state.get("sim_time", 0.0))),
                 "user": user or "ระบบ", "role": role, "tls": tls or "",
                 "label": self._label(tls), "event": event, "detail": detail}
        with self.lock:
            self.audit.append(entry)
            self.state["audit"] = self.audit[-60:]
        paths = [os.path.join(RUNS_DIR, "audit_all.csv")]
        if self.run_dir:
            paths.append(os.path.join(self.run_dir, "audit.csv"))
        for p in paths:
            new = not os.path.exists(p)
            with open(p, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(entry))
                if new:
                    w.writeheader()
                w.writerow(entry)
        return entry

    def _label(self, tls):
        if not tls:
            return ""
        if self.layout:
            return self.layout["junctions"][tls]["label"]
        return f"แยก {self.topo['agent_order'].index(tls) + 1}"

    # ------------------------------------------------------------- web inputs

    def touch(self, user):
        self.last_seen[user] = time.time()

    def start_run(self, cfg, user):
        if self.state["run"]["active"] or self.start_event.is_set():
            raise ValueError("มีรอบที่กำลังรันอยู่แล้ว")
        scenario = int(cfg.get("scenario", 2))
        demand = str(cfg.get("demand", "1.0"))
        seed = int(cfg.get("seed", 10001))
        speed = float(cfg.get("speed", 1))
        if scenario not in (0, 1, 2):
            raise ValueError("ช่วงเวลาไม่ถูกต้อง")
        if demand not in DEMANDS:
            raise ValueError("ระดับปริมาณรถไม่ถูกต้อง")
        if speed not in SPEEDS:
            raise ValueError("ความเร็วไม่ถูกต้อง")
        if not 0 <= seed < 2 ** 31:
            raise ValueError("seed ไม่ถูกต้อง")
        self.start_cfg = {"scenario": scenario, "demand": demand, "seed": seed,
                          "speed": speed, "user": user}
        self.stop_requested = False
        self.start_event.set()

    def _check_run_owner(self, user, role):
        """A viewer may run the simulation to watch it, but only steer a run they
        started; operators and admins may stop or pace anyone's run."""
        if role == "viewer" and self.state["run"].get("started_by") != user:
            raise ValueError("บัญชีผู้ชมจัดการได้เฉพาะรอบที่ตัวเองเริ่ม")

    def stop_run(self, user, role="operator"):
        if not self.state["run"]["active"]:
            raise ValueError("ไม่มีรอบที่กำลังรัน")
        self._check_run_owner(user, role)
        self.stop_requested = True
        self.log(user, "สั่งจบรอบก่อนเวลา")

    def set_speed(self, speed, user, role="operator"):
        speed = float(speed)
        if speed not in SPEEDS:
            raise ValueError("ความเร็วไม่ถูกต้อง")
        self._check_run_owner(user, role)
        with self.lock:
            self.state["run"]["speed"] = speed
        self.log(user, "เปลี่ยนความเร็ว", detail=("เร็วที่สุด" if speed == 0 else f"{speed:g}x"))

    def set_pause(self, paused, user, role="operator"):
        self._check_run_owner(user, role)
        with self.lock:
            self.state["run"]["paused"] = bool(paused)
        self.log(user, "หยุดชั่วคราว" if paused else "เล่นต่อ")

    def _check_tls(self, tls):
        if tls not in self.control:
            raise ValueError("ไม่พบแยกนี้")

    def set_mode(self, tls, mode, user):
        self._check_tls(tls)
        if mode not in ("ai", "recommend", "manual"):
            raise ValueError("โหมดไม่ถูกต้อง")
        with self.lock:
            c, node = self.control[tls], self.state["nodes"][tls]
            if c["mode"] != "ai" and c["owner"] not in (None, user) and mode != "ai":
                pass  # taking over from another operator is allowed; it is logged below
            prev_owner = c["owner"]
            c["mode"] = mode
            c["pending"] = None
            c["owner"] = None if mode == "ai" else user
            # entering manual holds whatever is showing, the safe default
            c["target"] = int(node["phase"]) if mode == "manual" else None
            node.update(mode=mode, owner=c["owner"], pending=None, target=c["target"])
        names = {"ai": "คืนให้ AI", "recommend": "เปลี่ยนเป็นโหมด AI แนะนำ",
                 "manual": "เปลี่ยนเป็นโหมดสั่งเอง (ค้างเฟสปัจจุบัน)"}
        detail = f"รับต่อจาก {prev_owner}" if prev_owner and prev_owner != user and mode != "ai" else ""
        self.log(user, names[mode], tls, detail)

    def command_phase(self, tls, phase, user):
        """manual: the phase to show from the next decision on.
        recommend: this operator's answer for the next decision only."""
        self._check_tls(tls)
        phase = int(phase)
        n_green = self.topo["nodes"][tls]["n_green"]
        if not 0 <= phase < n_green:
            raise ValueError(f"แยกนี้มีแค่ {n_green} เฟส")
        with self.lock:
            c = self.control[tls]
            if c["mode"] == "ai":
                raise ValueError("แยกนี้อยู่ในโหมด AI ให้เลือกโหมดควบคุมก่อน")
            c["owner"] = user
            if c["mode"] == "manual":
                c["target"] = phase
            else:
                c["pending"] = phase
            self.state["nodes"][tls].update(owner=user, pending=c["pending"], target=c["target"])
            ai = self.state["nodes"][tls]["ai_action"]
        if c["mode"] == "manual":
            self.log(user, f"สั่งเปิดเขียว เฟส {phase + 1}", tls)
        elif ai is not None and phase == ai:
            self.log(user, f"ยืนยันคำแนะนำ AI (เฟส {phase + 1})", tls)
        else:
            self.log(user, f"ไม่ใช้คำแนะนำ AI เลือกเฟส {phase + 1} แทน", tls,
                     f"AI เสนอเฟส {ai + 1}" if ai is not None else "")

    def release_user(self, user, reason):
        """Every junction this operator controls goes back to the AI."""
        released = []
        with self.lock:
            for t, c in self.control.items():
                if c["owner"] == user and c["mode"] != "ai":
                    c.update(mode="ai", target=None, pending=None, owner=None)
                    self.state["nodes"][t].update(mode="ai", owner=None, pending=None, target=None)
                    released.append(t)
        for t in released:
            self.log(user, "คืนให้ AI อัตโนมัติ", t, reason)
        return released

    def kill(self, tls, user):
        import signal
        self._check_tls(tls)
        with self.lock:
            pid = self.state["nodes"][tls]["pid"]
        if not pid:
            raise ValueError("ตัวควบคุมนี้ไม่ได้เชื่อมต่ออยู่")
        os.kill(pid, signal.SIGTERM)
        self.log(user, "ปิดโปรเซสตัวควบคุม (ทดสอบความทนทาน)", tls, f"pid {pid}")

    # ----------------------------------------------------------- the main loop

    def _watchdog(self):
        while True:
            time.sleep(2.0)
            owners = {c["owner"] for c in self.control.values() if c["owner"]}
            for u in owners:
                if time.time() - self.last_seen.get(u, 0) > OWNER_TIMEOUT_S:
                    self.release_user(u, f"ไม่ได้รับสัญญาณจากหน้าจอเกิน {OWNER_TIMEOUT_S:.0f} วินาที")

    def _build_layout_now(self):
        """The map has to show before the first run, so open the network once
        (headless SUMO, no vehicles stepped) just to read the signal programs."""
        env = env_creator({"net_file": self.topo["net_file"], "route_file": route_files("1.0"),
                           "sim_max_time": self.args.sim_time, "use_gui": False,
                           "action_mode": self.action_mode})
        try:
            env.reset(seed=0, options={"route_idx": 0})
            self.layout = build_layout(self.topo["net_file"], self.topo, env.tls_phases)
        finally:
            env.close()

    def run_forever(self):
        threading.Thread(target=self._watchdog, daemon=True).start()
        self._build_layout_now()
        print(">> console ready - start a run from the browser")
        try:
            while True:
                self.start_event.wait()
                cfg = self.start_cfg
                try:
                    self._episode(cfg)
                except Exception as e:      # a failed run must not take the console down
                    import traceback
                    traceback.print_exc()
                    self.log(None, "รอบนี้ล้มเหลว", detail=str(e))
                finally:
                    with self.lock:
                        self.state["run"]["active"] = False
                        self.state["running"] = False
                    self.start_event.clear()
        except KeyboardInterrupt:
            print("\n>> console stopped")
        finally:
            for link in list(self.links.values()):
                link.send({"type": "shutdown"})

    def _wait_window(self, until):
        """Sleep until the decision moment, honouring pause, speed changes and stop."""
        while True:
            if self.stop_requested:
                return
            with self.lock:
                paused = self.state["run"]["paused"]
            if paused:
                with self.lock:
                    self.state["run"]["next_decision_at"] = None
                time.sleep(0.1)
                until = time.time() + self._period() * 0.5
                continue
            with self.lock:
                self.state["run"]["next_decision_at"] = until
            left = until - time.time()
            if left <= 0:
                return
            time.sleep(min(0.1, left))

    def _period(self):
        speed = self.state["run"]["speed"]
        return 0.0 if speed == 0 else self.topo["decision_interval"] / speed

    def _episode(self, cfg):
        run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        tripinfo = os.path.join(self.run_dir, "tripinfo.xml")
        scenario = SCENARIOS[cfg["scenario"]]

        extra = []
        if self.args.gui:
            delay = 0 if cfg["speed"] == 0 else int(1000 / cfg["speed"])
            extra = ["--start", "--quit-on-end", "--delay", str(delay)]
        env = env_creator({
            "net_file": self.topo["net_file"],
            "route_file": route_files(cfg["demand"]),
            "sim_max_time": self.args.sim_time,
            "use_gui": self.args.gui,
            "action_mode": self.action_mode,
            "tripinfo_file": tripinfo,
            "extra_sumo_args": extra,
        })
        agents = list(env.possible_agents)

        with self.lock:
            self.audit = []
            self.alerts = {}
            self.state.update(step=0, sim_time=0.0, running=True, history=[],
                              alerts=[], alert_log=[], audit=[], scenario=scenario,
                              seed=cfg["seed"])
            self.state["metrics"].update(reward=0.0, delay_veh_h=0.0, total_queue=0)
            self.state["run"].update(active=True, id=run_id, scenario=scenario,
                                     demand=cfg["demand"], seed=cfg["seed"],
                                     speed=cfg["speed"], paused=False, started_by=cfg["user"])
            for node in self.state["nodes"].values():
                node.update(fallbacks=0, decisions=0, operator_steps=0, forced=None,
                            ai_action=None, probs=None, applied=None, source=None)
            live = [l for l in self.links.values() if l.alive]
        # controllers carry neighbour reports between steps; a new episode
        # starts at sim time 0 again, so they must drop the old ones
        for link in live:
            link.send({"type": "reset"})

        self.log(cfg["user"], "เริ่มรอบ",
                 detail=f"ช่วง{SCENARIO_TH[scenario]}, ปริมาณรถ {cfg['demand']} เท่า, "
                        f"seed {cfg['seed']}, ความเร็ว "
                        + ("เร็วที่สุด" if cfg["speed"] == 0 else f"{cfg['speed']:g}x"))

        env.reset(seed=cfg["seed"], options={"route_idx": cfg["scenario"]})
        if self.layout is None:
            self.layout = build_layout(self.topo["net_file"], self.topo, env.tls_phases)

        self.sim_time = 0.0
        step, cum_reward, delay_veh_s, step_dur = 0, 0.0, 0.0, 0.0
        interval = self.topo["decision_interval"]
        try:
            while env.agents and not self.stop_requested:
                t_top = time.time()
                self.pending_obs = {t: self.gather(env, t) for t in agents}
                total_q = 0
                with self.lock:
                    for t in agents:
                        q, phase, _, since = self.pending_obs[t]
                        ph = env.tls_phases[t]
                        self.state["nodes"][t].update(
                            queues=q, phase=phase, total_queue=sum(q), time_since=since,
                            served=[round(s) for s in ph["time_since_served"]])
                        total_q += sum(q)

                ai_actions = self.collect_actions(step, agents)
                with self.lock:
                    for t in agents:
                        self.state["nodes"][t]["ai_action"] = int(ai_actions[t])
                self._update_alerts(agents)

                self._wait_window(t_top + max(0.0, self._period() - step_dur))
                if self.stop_requested:
                    break

                actions, source = self._apply_controls(ai_actions)
                t_step = time.time()
                obs, rewards, terms, truncs, _ = env.step(actions)
                step_dur = time.time() - t_step

                self._note_forced(env, actions, source)
                step += 1
                self.sim_time = env.sim_step
                cum_reward += float(np.mean(list(rewards.values()))) if rewards else 0.0
                delay_veh_s += total_q * interval
                try:
                    running = env.conn.vehicle.getIDCount() if env.agents else 0
                except Exception:
                    running = 0
                with self.lock:
                    self.state.update(step=step, sim_time=self.sim_time,
                                      running_vehicles=running,
                                      connected=sum(1 for l in self.links.values() if l.alive))
                    self.state["metrics"].update(reward=cum_reward,
                                                 delay_veh_h=delay_veh_s / 3600.0,
                                                 total_queue=total_q)
                    self.state["history"].append(
                        {"step": step, "sim_time": self.sim_time, "queue": total_q,
                         "delay_veh_h": delay_veh_s / 3600.0,
                         "operator": sum(1 for s in source.values() if s == "operator")})
        finally:
            completed = not self.stop_requested and self.sim_time >= self.args.sim_time - interval
            env.close()                       # flushes tripinfo, incl. unfinished vehicles
            with self.lock:
                self.state["running"] = False
                self.state["run"]["next_decision_at"] = None
            try:
                self._write_report(run_id, cfg, scenario, completed)
            finally:
                self.log(None, "จบรอบ" if completed else "จบรอบ (ก่อนครบเวลา)")
                with self.lock:
                    self.state["run"]["last_report"] = run_id
                self.run_dir = None

    # ------------------------------------------------------------ per decision

    def _apply_controls(self, ai_actions):
        actions, source = {}, {}
        with self.lock:
            for t, a in ai_actions.items():
                c, node = self.control[t], self.state["nodes"][t]
                src = "fallback" if node["status"] == "dead" else "ai"
                if c["mode"] == "manual" and c["target"] is not None:
                    a, src = c["target"], "operator"
                elif c["mode"] == "recommend" and c["pending"] is not None:
                    a, src = c["pending"], ("confirmed" if c["pending"] == a else "operator")
                    c["pending"] = None
                actions[t], source[t] = int(a), src
                node.update(applied=int(a), source=src, pending=c["pending"])
                if src in ("operator", "confirmed"):
                    node["operator_steps"] += 1
        return actions, source

    def _note_forced(self, env, actions, source):
        """sumo_env's safety rules may have overridden an operator's request."""
        for t, src in source.items():
            if src not in ("operator", "confirmed"):
                with self.lock:
                    self.state["nodes"][t]["forced"] = None
                continue
            shown = env.tls_phases[t]["current_green_idx"]
            if shown != actions[t]:
                why = (f"เฟส {actions[t] + 1} เขียวต่อเนื่องถึงเพดานแล้ว (ราว 70 วินาที)"
                       if self.state["nodes"][t]["phase"] == actions[t]
                       else "มีเฟสอื่นรอเกิน 180 วินาที")
                msg = f"ระบบเปลี่ยนเป็นเฟส {shown + 1} แทน ({why})"
                with self.lock:
                    c = self.control[t]
                    if c["mode"] == "manual":
                        # A standing manual command would pull the light straight
                        # back to the phase the safety rule just ended - another
                        # 5 s yellow each time. Hold what is showing instead and
                        # let the operator choose again.
                        c["target"] = int(shown)
                        self.state["nodes"][t]["target"] = int(shown)
                        msg += f" จากนี้ค้างเฟส {shown + 1} ไว้ เลือกเฟสใหม่ได้"
                    self.state["nodes"][t]["forced"] = msg
                self.log(None, "กฎความปลอดภัยแทนคำสั่ง", t, msg)
            else:
                with self.lock:
                    self.state["nodes"][t]["forced"] = None

    def _update_alerts(self, agents):
        now = float(self.sim_time)
        found = {}
        lay = self.layout["junctions"] if self.layout else {}
        for t in agents:
            node = self.state["nodes"][t]
            q = node["queues"] or []
            if q and max(q) >= QUEUE_ALERT_LANE:
                i = int(np.argmax(q))
                side = lay[t]["lanes"][i]["from"] if t in lay and i < len(lay[t]["lanes"]) else ""
                found[(t, "queue")] = ("warn", f"คิวยาว: ขาเข้าจากทิศ{side} {max(q)} คัน")
            # Only a phase with vehicles actually waiting is worth an alert:
            # skipping an empty approach is exactly what phase selection is for.
            served = node["served"] or []
            if t in lay and served:
                # queues arrive in the topology's lane order, which layout keeps
                laneq = {ln["id"]: (q[i] if i < len(q) else 0) for i, ln in enumerate(lay[t]["lanes"])}
                waiting = [(served[i], i, sum(laneq.get(ln, 0) for ln in ph["lanes"]))
                           for i, ph in enumerate(lay[t]["phases"]) if i < len(served)]
                waiting = [w for w in waiting if w[0] >= STARVE_ALERT_S and w[2] > 0]
                if waiting:
                    s_, i, nq = max(waiting)
                    found[(t, "starve")] = ("warn", f"เฟส {i + 1} มีรถรอ {nq} คัน "
                                                    f"แต่ไม่ได้ไฟเขียวมา {s_} วินาที")
            if node["status"] == "dead":
                found[(t, "dead")] = ("crit", "ตัวควบคุมขาดการติดต่อ ใช้โหมดสำรอง (ค้างไฟเดิม)")
            elif node["status"] == "degraded":
                found[(t, "link")] = ("info", "ข้อมูลจากแยกข้างเคียงขาดหาย")
        with self.lock:
            for key, (sev, msg) in found.items():
                a = self.alerts.get(key)
                if a:
                    a.update(msg=msg, last=now, missing=0)
                else:
                    self.alerts[key] = {"tls": key[0], "kind": key[1], "sev": sev, "msg": msg,
                                        "first": now, "last": now, "missing": 0,
                                        "label": self._label(key[0])}
            # A condition that flickers (one car arriving and leaving) would
            # otherwise open and close the same alert every decision; it only
            # ends after it has been absent for ALERT_GRACE decisions in a row.
            for key in [k for k in self.alerts if k not in found]:
                a = self.alerts[key]
                a["missing"] += 1
                if a["missing"] >= ALERT_GRACE:
                    self.alerts.pop(key)
                    a["ended"] = a["last"]
                    self.state["alert_log"] = (self.state["alert_log"] + [a])[-80:]
            order = {"crit": 0, "warn": 1, "info": 2}
            self.state["alerts"] = sorted(self.alerts.values(),
                                          key=lambda a: (order[a["sev"]], a["first"]))

    # ------------------------------------------------------------------ report

    def _write_report(self, run_id, cfg, scenario, completed):
        tripinfo = os.path.join(RUNS_DIR, run_id, "tripinfo.xml")
        metrics = summarize_tripinfo(parse_tripinfo(tripinfo)) if os.path.exists(tripinfo) else {}
        metrics = {k: (None if v != v else v) for k, v in metrics.items()}   # NaN -> None
        if metrics.get("network_total_delay") is not None:
            metrics["network_total_delay"] /= 3600.0                        # veh-s -> veh-h

        refs = {}
        comparable = completed and cfg["seed"] in REPORTED_SEEDS
        if comparable:
            methods = [self.ai_method if k == "ai" else m for k, m, _ in REFERENCES]
            rows = reference_rows(cfg["demand"], scenario, cfg["seed"], methods)
            for (key, m, label), method in zip(REFERENCES, methods):
                vals = dict(rows.get(method, {}))
                if "network_total_delay" in vals:
                    vals["network_total_delay"] /= 3600.0
                refs[key] = {"label": label, "method": method, "values": vals}

        commands = [a for a in self.audit if a["user"] != "ระบบ" and a["tls"]]
        per_junction = []
        for t in self.topo["agent_order"]:
            n = self.state["nodes"][t]
            per_junction.append({"tls": t, "label": self._label(t),
                                 "operator_steps": n["operator_steps"],
                                 "operator_minutes": round(n["operator_steps"] * 15 / 60, 1),
                                 "fallback_steps": n["fallbacks"]})
        operator_used = any(p["operator_steps"] for p in per_junction)

        check = None
        ai_ref = refs.get("ai", {}).get("values", {})
        if comparable and not operator_used and ai_ref and metrics.get("corridor_travel_time"):
            check = all(abs(metrics[k] - ai_ref[k]) < 1e-6 for k, *_ in REPORT_METRICS
                        if k in ai_ref and metrics.get(k) is not None)

        report = {
            "id": run_id, "created": _now(), "scenario": scenario,
            "scenario_th": SCENARIO_TH[scenario], "demand": cfg["demand"], "seed": cfg["seed"],
            "speed": cfg["speed"], "started_by": cfg["user"], "completed": completed,
            "sim_time": self.sim_time, "comparable": comparable, "metrics": metrics,
            "metric_spec": REPORT_METRICS, "references": refs,
            "operator_used": operator_used, "reproduces_ai": check,
            "n_commands": len(commands), "per_junction": per_junction,
            "alerts": self.state["alert_log"] + list(self.alerts.values()),
            "ai_method": self.ai_method,
        }
        with open(os.path.join(RUNS_DIR, run_id, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f">> run {run_id}: report written"
              + (" - reproduces the published AI row" if check else ""))

    def _latest_report(self):
        runs = list_runs()
        return runs[0]["id"] if runs else None


def list_runs():
    out = []
    if not os.path.isdir(RUNS_DIR):
        return out
    for rid in sorted(os.listdir(RUNS_DIR), reverse=True):
        p = os.path.join(RUNS_DIR, rid, "report.json")
        if RUN_ID.match(rid) and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            out.append({k: r.get(k) for k in ("id", "created", "scenario_th", "demand", "seed",
                                               "completed", "operator_used", "n_commands",
                                               "started_by", "reproduces_ai")})
    return out


def load_report(run_id):
    if not RUN_ID.match(run_id or ""):
        return None
    p = os.path.join(RUNS_DIR, run_id, "report.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def run_audit_path(run_id):
    if not RUN_ID.match(run_id or ""):
        return None
    p = os.path.join(RUNS_DIR, run_id, "audit.csv")
    return p if os.path.exists(p) else None
