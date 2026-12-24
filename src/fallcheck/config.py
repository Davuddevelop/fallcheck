# Reads the YAML file that describes the observation, the action and the test box, and checks it.
# Typos in a config are a classic silent bug, so unknown keys are errors, not ignored.
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import dataclass, field

import yaml

# Observation terms fallcheck knows how to build, and their size. "n" = number of joints the term reads.
KNOWN_TERMS = {"base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos": "n", "joint_vel": "n", "last_action": "n",
               "command": "value",      # as many numbers as the constant listed in the YAML (e.g. a velocity command)
               "gait_phase": 4}         # cos and sin of a walking clock for two legs, half a cycle apart; 2 with `period`
# Keys each term may carry besides `term` and `scale`.
TERM_KEYS = {"base_lin_vel": {"site"}, "base_ang_vel": {"site"}, "command": {"value"}, "joint_pos": {"joints"},
             "joint_vel": {"joints"}, "gait_phase": {"freq_hz", "period"}}
# Settings added later. Left out of the fingerprint when unused, so older runs files still match their config.
OPTIONAL = (("robot", "keyframe"), ("push", "body"), ("fall", "body"))

# Some policies see the last few steps of each term, not only the newest. `history: 5` on a term, or for every term:
#     history: {steps: 5, newest_first: false, by_frame: false}
# The observation is built term by term, each term's steps oldest first. `by_frame` puts all terms of one step together
# instead, step after step. At the start the history is filled with the first observation.
HISTORY = {"steps": 1, "newest_first": False, "by_frame": False}
MAX_HISTORY = 100

# A fixed delay in whole control steps (20 ms each at 50 Hz), none unless asked for:
#     delay: {observation_steps: 1, action_steps: 1}
# observation_steps: the sensor readings the policy gets are that old. action_steps: the motors follow each action that late.
DELAY = {"observation_steps": 0, "action_steps": 0}
MAX_DELAY = 100

# The conditions the test box varies, in a fixed order (the order is part of the sampling seed logic).
CONDITIONS = ("push_impulse", "push_yaw_deg", "push_time", "slope_deg",
              "payload_kg", "friction", "motor_weakness_pct")

# Everything optional has a default here. These are the numbers from the README.
DEFAULTS = {
    "robot": {"base_body": "torso", "init_height": 0.25, "keyframe": ""},
    "control": {"rate_hz": 50},
    "box": {                                   # each condition is sampled uniformly in [lo, hi]
        "push_impulse": [0.0, 5.0],            # N*s, the REQUESTED impulse
        "push_yaw_deg": [0.0, 360.0],          # direction of the push, degrees around vertical
        "push_time": [0.5, 1.5],               # s, when the push starts
        "slope_deg": [0.0, 10.0],              # ground slope
        "payload_kg": [0.0, 2.0],              # extra mass on the torso
        "friction": [0.5, 1.0],                # floor sliding friction coefficient
        "motor_weakness_pct": [0.0, 15.0],     # % of motor torque lost
    },
    "push": {"window_s": 0.05, "body": ""},    # a force held for about this long, on the base body unless `body` names one
    "fall": {"tilt_deg": 35.0, "min_height": 0.12, "grace_s": 0.3, "body": ""},   # `body`: whose tilt counts (default: the base)
    "episode": {"duration_s": 5.0},
    "noise": {"init_joint_rad": 0.02, "policy_action_std": 0.0},
}
REQUIRED = ("observation", "action")


@dataclass
class Config:
    base_body: str
    init_height: float
    obs_terms: list                 # [(name, scale), ...] in the order the policy expects
    joint_names: list               # action joints, in policy output order
    default_pos: list               # default stance angle for each joint (rad)
    action_scale: float | list      # target = default + action_scale * action (rad); a list = one per joint
    rate_hz: float
    box: dict
    push_window_s: float
    fall_tilt_deg: float
    fall_min_height: float
    fall_grace_s: float
    duration_s: float
    init_noise_rad: float
    policy_noise_std: float
    command: list = field(default_factory=list)   # the constant numbers of the `command` term, if there is one
    lin_vel_site: str = ""                          # optional: measure base_lin_vel at this site (like an IMU velocimeter)
    ang_vel_site: str = ""                          # optional: measure base_ang_vel at this site (like an IMU gyro)
    term_joints: dict = field(default_factory=dict)  # term position -> (joint names, their defaults or None)
    gait_freq_hz: float = 0.0                       # step frequency of the `gait_phase` clock (4 numbers)
    gait_period_s: float = 0.0                      # or: seconds per step cycle of the one-clock form (2 numbers)
    keyframe: str = ""                              # a keyframe of the model to start from (holds joints the policy does not drive)
    push_body: str = ""
    fall_body: str = ""
    history: list = field(default_factory=list)     # for each term, how many steps of it the policy sees (1 = only the newest)
    newest_first: bool = False                      # order of the steps in the observation
    by_frame: bool = False                          # all terms of one step together, instead of all steps of one term
    obs_delay: int = 0                              # control steps by which the sensor readings are late
    action_delay: int = 0                           # control steps by which the motors follow an action late
    resolved: dict = field(repr=False, default_factory=dict)   # the full merged settings
    hash: str = ""                                              # short fingerprint of `resolved`

    @property
    def n_actions(self) -> int:
        return len(self.joint_names)

    def term_size(self, name: str, i: int | None = None) -> int:
        size = KNOWN_TERMS[name]
        if name == "gait_phase" and self.gait_period_s:
            return 2
        if isinstance(size, int):
            return size
        if size == "value":
            return len(self.command)
        return len(self.term_joints[i][0]) if i in self.term_joints else self.n_actions

    def steps(self, i: int) -> int:
        """How many steps of term `i` are in the observation."""
        return self.history[i] if self.history else 1

    def term_columns(self) -> list:
        """For each term, the places of its numbers in the observation the policy gets (all its steps)."""
        sizes = [self.term_size(n, i) for i, (n, _) in enumerate(self.obs_terms)]
        out, at = [], 0
        for i, size in enumerate(sizes):
            if self.by_frame:                       # every term has the same number of steps here
                out.append([t * sum(sizes) + at + k for t in range(self.steps(i)) for k in range(size)])
                at += size
            else:
                out.append(list(range(at, at + size * self.steps(i))))
                at += size * self.steps(i)
        return out

    @property
    def obs_dim(self) -> int:
        return sum(self.term_size(n, i) * self.steps(i) for i, (n, _) in enumerate(self.obs_terms))

    def describe_obs(self) -> str:
        parts = [f"{n}({self.term_size(n, i)}" + (f" x {self.steps(i)} steps" if self.steps(i) > 1 else "") + ")"
                 for i, (n, _) in enumerate(self.obs_terms)]
        order = ""
        if any(h > 1 for h in self.history):
            order = (f" ({'frame by frame' if self.by_frame else 'term by term'}, "
                     f"{'newest' if self.newest_first else 'oldest'} step first)")
        return " + ".join(parts) + f" = {self.obs_dim}" + order


def _merge(base: dict, extra: dict, path: str = "") -> dict:
    """Overlay `extra` on `base`; unknown keys are an error with a helpful message."""
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if k not in base:
            raise ValueError(f"Unknown setting '{path}{k}'. Valid here: {sorted(base)}")
        if isinstance(base[k], dict) and not isinstance(v, dict):
            raise ValueError(f"'{path}{k}' must be a section with {sorted(base[k])} under it, got {v!r}. Delete the line to use the defaults.")
        out[k] = _merge(base[k], v, f"{path}{k}.") if isinstance(base[k], dict) else v
    return out


def _number(value, what: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = math.nan
    if isinstance(value, bool) or not math.isfinite(out):
        raise ValueError(f"{what} must be a number, got {value!r}")
    return out


def read_yaml(path: str, loader=yaml.SafeLoader):
    """The file as YAML, with mistakes in one plain line."""
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder; give the .yaml file itself.")
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.load(f, Loader=loader)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        tab = " YAML does not allow tabs for indenting: use spaces." if "\\t" in str(e) else ""
        raise ValueError(f"{path} is not valid YAML{where}: {getattr(e, 'problem', None) or e}.{tab}") from e
    except UnicodeDecodeError as e:
        raise ValueError(f"{path} is not a text file.") from e


def _steps(value, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_HISTORY:
        raise ValueError(f"{what} must be a whole number of steps from 1 to {MAX_HISTORY}, got {value!r}")
    return value


def _action_scale(value, joints: list, path: str):
    """One number, or one per joint (a mapping by joint name, or a list in action.joints order). All equal = one number."""
    if isinstance(value, dict):
        if set(value) != set(joints):
            odd = sorted(set(value) ^ set(joints))
            raise ValueError(f"{path}: action.scale must name exactly the joints in action.joints; these differ: {', '.join(map(str, odd[:4]))}")
        value = [value[j] for j in joints]
    if not isinstance(value, list):
        return float(value)
    if len(value) != len(joints):
        raise ValueError(f"{path}: action.scale lists {len(value)} numbers for {len(joints)} joints")
    value = [float(v) for v in value]
    return value[0] if len(set(value)) == 1 else value


def load_config(path: str, allow_unconfirmed: bool = False) -> Config:
    raw = read_yaml(path) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a list of settings like 'observation:' and 'action:', got a {type(raw).__name__}.")
    for key in REQUIRED:
        if key not in raw:
            raise ValueError(f"{path}: missing required section '{key}'")
    user = {k: v for k, v in raw.items() if k not in REQUIRED and k not in ("history", "delay")}
    cfg = _merge(DEFAULTS, user)
    past = raw.get("history") or {}
    if not isinstance(past, dict):
        raise ValueError(f"{path}: 'history' is written as  history: {{steps: 5}}")
    past = _merge(HISTORY, past, "history.")
    every = _steps(past["steps"], f"{path}: history.steps")
    for key in ("newest_first", "by_frame"):
        if not isinstance(past[key], bool):
            raise ValueError(f"{path}: history.{key} must be true or false")

    late = raw.get("delay") or {}
    if not isinstance(late, dict):
        raise ValueError(f"{path}: 'delay' is written as  delay: {{observation_steps: 1, action_steps: 1}}")
    late = _merge(DELAY, late, "delay.")
    for key, v in late.items():
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= MAX_DELAY:
            raise ValueError(f"{path}: delay.{key} must be a whole number of control steps from 0 to {MAX_DELAY}, got {v!r}")

    # --- observation layout ---
    terms, command, lin_vel_site, ang_vel_site = [], [], "", ""
    term_joints, extras, gait_freq, gait_period, history = {}, [], 0.0, 0.0, []
    if not isinstance(raw["observation"], list) or not raw["observation"]:
        raise ValueError(f"{path}: 'observation' must be a list of terms, one per line:  - {{term: joint_pos}}")
    for item in raw["observation"]:
        name = item.get("term") if isinstance(item, dict) else None
        if name not in KNOWN_TERMS:
            raise ValueError(f"{path}: unknown observation term {name!r}. Known: {sorted(KNOWN_TERMS)}")
        extra = set(item) - {"term", "scale", "history"} - TERM_KEYS.get(name, set())
        if extra:
            raise ValueError(f"{path}: observation term '{name}' has unknown keys {sorted(extra)}")
        keep = {}
        history.append(_steps(item.get("history", every), f"{path}: {name} 'history'"))
        if history[-1] > 1:
            keep["history"] = history[-1]
        if name == "command":
            if command:
                raise ValueError(f"{path}: the 'command' term can appear only once")
            value = item.get("value")
            if not isinstance(value, list) or not value or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                raise ValueError(f"{path}: the 'command' term needs a list of numbers, for example  value: [0.0, 0.0, 0.0]  (a velocity command of zero = stand still)")
            command = keep["value"] = [float(v) for v in value]
        if "site" in item:
            if not isinstance(item["site"], str) or not item["site"]:
                raise ValueError(f"{path}: {name} 'site' must be the name of a site in the model")
            keep["site"] = item["site"]
            if name == "base_lin_vel":
                lin_vel_site = item["site"]
            else:
                ang_vel_site = item["site"]
        if "joints" in item:                       # joints the policy reads but need not drive, such as arms
            j = item["joints"]
            names = list(j) if isinstance(j, (dict, list)) else []
            if not names or not all(isinstance(n, str) for n in names):
                raise ValueError(f"{path}: {name} 'joints' must be a list of joint names, or a mapping of name to default angle")
            term_joints[len(terms)] = (names, [float(v) for v in j.values()] if isinstance(j, dict) else None)
            keep["joints"] = dict(j) if isinstance(j, dict) else names
        if name == "gait_phase" and (gait_freq or gait_period):
            raise ValueError(f"{path}: the 'gait_phase' term can appear only once")
        if name == "gait_phase" and "period" in item:
            period = item["period"]
            if "freq_hz" in item:
                raise ValueError(f"{path}: give the 'gait_phase' term 'freq_hz' (4 numbers) or 'period' (2 numbers), not both")
            if not isinstance(period, (int, float)) or isinstance(period, bool) or not 0.05 < period <= 20:
                raise ValueError(f"{path}: the 'gait_phase' period is the length of one step cycle in seconds, for example  period: 0.6")
            gait_period = keep["period"] = float(period)
        elif name == "gait_phase":
            freq = item.get("freq_hz")
            if not isinstance(freq, (int, float)) or isinstance(freq, bool) or not 0 < freq < 20:
                raise ValueError(f"{path}: the 'gait_phase' term needs the step frequency, for example  freq_hz: 1.4")
            gait_freq = keep["freq_hz"] = float(freq)
        terms.append((name, _number(item.get("scale", 1.0), f"{path}: {name} 'scale'")))
        extras.append(keep)

    stacked = max(history, default=1) > 1          # with one step of everything, order and layout mean nothing
    newest_first, by_frame = stacked and past["newest_first"], stacked and past["by_frame"]
    if by_frame and len(set(history)) > 1:
        raise ValueError(f"{path}: history.by_frame needs the same number of steps for every term, got {history}")

    # --- action layout ---
    act = raw["action"]
    if not isinstance(act, dict):
        raise ValueError(f"{path}: 'action' must have 'scale' and 'joints' under it.")
    for key in ("scale", "joints"):
        if act.get(key) is None:
            raise ValueError(f"{path}: action.{key} is missing.")
    if set(act) - {"scale", "joints", "confirmed_order"}:
        raise ValueError(f"{path}: 'action' may only contain 'scale', 'joints' and 'confirmed_order'")
    # A starter file from `fallcheck inspect` lists joints in the MODEL's order, which may not be the order the
    # policy outputs them in. Nothing can detect that wrong order automatically (the run just goes wrong silently),
    # so a starter file carries confirmed_order: false and fallcheck refuses to run until a human sets it to true.
    confirmed = act.get("confirmed_order", True)
    if not isinstance(confirmed, bool):
        raise ValueError(f"{path}: action.confirmed_order must be true or false")
    if not confirmed and not allow_unconfirmed:
        raise ValueError(f"{path}: the joint order in action.joints has not been confirmed. Check that the joints are listed "
                         "in the same order your policy outputs its actions, then set action.confirmed_order: true "
                         "(or delete that line).")
    joints = act["joints"]                      # mapping: joint name -> default angle
    if not isinstance(joints, dict) or not joints:
        raise ValueError(f"{path}: action.joints must map each joint name to its default angle")

    for j, q in joints.items():
        _number(q, f"{path}: the default angle of joint '{j}' in action.joints")
    try:
        scale = _action_scale(act["scale"], list(joints), path)
    except TypeError as e:
        raise ValueError(f"{path}: action.scale must be a number, or one number per joint.") from e

    # --- the test box ---
    for name, rng in cfg["box"].items():
        if not isinstance(rng, list) or len(rng) != 2:
            raise ValueError(f"{path}: box.{name} must be [low, high], got {rng!r}. To hold it at one value write [x, x].")
        low, high = (_number(v, f"{path}: box.{name}") for v in rng)
        if low > high:
            raise ValueError(f"{path}: box.{name} must be [low, high] with low <= high, got {rng}")
    if float(cfg["box"]["friction"][0]) < 0:
        raise ValueError(f"{path}: box.friction cannot be negative, got {cfg['box']['friction']}")
    for section, key in (("control", "rate_hz"), ("push", "window_s"), ("episode", "duration_s")):
        if _number(cfg[section][key], f"{path}: {section}.{key}") <= 0:
            raise ValueError(f"{path}: {section}.{key} must be more than 0, got {cfg[section][key]!r}")
    for section, key in (("robot", "init_height"), ("fall", "tilt_deg"), ("fall", "min_height"), ("fall", "grace_s"),
                         ("noise", "init_joint_rad"), ("noise", "policy_action_std")):
        _number(cfg[section][key], f"{path}: {section}.{key}")

    stored = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    for section, key in OPTIONAL:
        if not stored[section][key]:
            del stored[section][key]
    resolved = {**stored, "observation": [{"term": n, "scale": s, **keep} for (n, s), keep in zip(terms, extras)],
                "action": {"scale": dict(zip(joints, scale)) if isinstance(scale, list) else scale, "joints": dict(joints)}}
    order = {k: True for k, v in (("newest_first", newest_first), ("by_frame", by_frame)) if v}
    if order:                                       # left out when unused, so the fingerprint stays as it was
        resolved["history"] = order
    if any(late.values()):
        resolved["delay"] = {k: v for k, v in late.items() if v}
    digest = hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:12]
    return Config(
        base_body=cfg["robot"]["base_body"], init_height=float(cfg["robot"]["init_height"]),
        obs_delay=late["observation_steps"], action_delay=late["action_steps"],
        obs_terms=terms, history=history, newest_first=newest_first, by_frame=by_frame, command=command, lin_vel_site=lin_vel_site, ang_vel_site=ang_vel_site, term_joints=term_joints,
        gait_freq_hz=gait_freq, gait_period_s=gait_period, keyframe=cfg["robot"]["keyframe"], push_body=cfg["push"]["body"], fall_body=cfg["fall"]["body"], joint_names=list(joints), default_pos=[float(v) for v in joints.values()],
        action_scale=scale, rate_hz=float(cfg["control"]["rate_hz"]),
        box={k: (float(v[0]), float(v[1])) for k, v in cfg["box"].items()},
        push_window_s=float(cfg["push"]["window_s"]),
        fall_tilt_deg=float(cfg["fall"]["tilt_deg"]), fall_min_height=float(cfg["fall"]["min_height"]),
        fall_grace_s=float(cfg["fall"]["grace_s"]), duration_s=float(cfg["episode"]["duration_s"]),
        init_noise_rad=float(cfg["noise"]["init_joint_rad"]),
        policy_noise_std=float(cfg["noise"]["policy_action_std"]),
        resolved=resolved, hash=digest)
