# The simulator side: one robot in MuJoCo, one episode at a time, with the test conditions applied.
# Also the push model (requested vs delivered impulse) and the fall rule.
from __future__ import annotations

import contextlib
import hashlib
import math
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from .config import Config
from .policy import check_finite
from .sampling import Conditions

GRAVITY_DIR = np.array([0.0, 0.0, -1.0])
# Terms read from the robot's sensors, so an observation delay makes them late. The policy's own last action, its
# command and its clock are not measured, and are always current.
SENSED = ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
# MuJoCo's warnings for a simulation that has blown up. It then RESETS the robot by itself and carries on, so without
# looking at these a blown-up run ends standing in its start pose and would be counted as "did not fall".
BLOWN = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC,
         mujoco.mjtWarning.mjWARN_BADCTRL)


def _ignore(message: str) -> None:
    pass


@contextlib.contextmanager
def _quiet():
    """Without this MuJoCo prints every blow-up and writes MUJOCO_LOG.TXT where the user stands. The warnings are still
    counted in data.warning, which blew_up() reads. Only around fallcheck's own physics calls, and a handler the caller
    installed is left in place."""
    if mujoco.get_mju_user_warning() is not None:
        yield
        return
    mujoco.set_mju_user_warning(_ignore)
    try:
        yield
    finally:
        mujoco.set_mju_user_warning(None)


@dataclass
class RunResult:
    fell: bool
    fall_time: float | None      # seconds when the confirmed fall began
    max_tilt_deg: float
    requested_impulse: float     # N*s the user asked for
    delivered_impulse: float     # N*s the simulator actually applied
    steps: int
    final_hash: str              # fingerprint of the final state, for bit-for-bit replay checks
    blew_up: bool = False        # the simulation itself failed (NaN or huge values); counted as a fall, never as "up"


class Env:
    """Wraps one MuJoCo model. `reset` applies the conditions, `step` advances one control step."""

    def __init__(self, model_path: str, cfg: Config):
        self.cfg = cfg
        m = self.model = model_path if isinstance(model_path, mujoco.MjModel) else mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(m)
        self._find_ids()
        # How many physics steps fit into one policy step (must be a whole number).
        ratio = (1.0 / cfg.rate_hz) / m.opt.timestep
        self.substeps = round(ratio)
        if self.substeps < 1 or abs(ratio - self.substeps) > 1e-6:
            raise ValueError(f"control rate {cfg.rate_hz} Hz is not a whole multiple of the physics timestep "
                             f"{m.opt.timestep} s (ratio {ratio:.4f}). Change control.rate_hz or the model timestep.")
        self.dt = self.substeps * m.opt.timestep           # length of one control step, seconds
        self.n_steps = round(cfg.duration_s / self.dt)
        if self.n_steps < 1:
            raise ValueError(f"episode.duration_s {cfg.duration_s:g} is shorter than one control step ({self.dt:g} s).")
        self.grace_steps = max(1, round(cfg.fall_grace_s / self.dt))
        # Remember the original model numbers; every reset starts from them, then applies the conditions.
        names = ("body_mass", "body_inertia", "geom_friction", "geom_quat", "pair_friction",
                 "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "jnt_actfrcrange")
        self._orig = {n: getattr(m, n).copy() for n in names}
        self.default = np.array(cfg.default_pos)
        self.action_scale = np.array(cfg.action_scale) if isinstance(cfg.action_scale, list) else cfg.action_scale
        self.last_action = np.zeros(cfg.n_actions)

    # ---------- setup helpers ----------
    def _find_ids(self):
        m, cfg = self.model, self.cfg
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cfg.base_body)
        if self.base < 0:
            raise ValueError(f"Model has no body called '{cfg.base_body}' (robot.base_body in the YAML).")
        jid = m.body_jntadr[self.base]
        if m.body_jntnum[self.base] != 1 or m.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Body '{cfg.base_body}' must have exactly one free joint (a floating base).")
        def named(kind, name: str, what: str) -> int:
            i = mujoco.mj_name2id(m, kind, name)
            if i < 0:
                raise ValueError(f"Model has no {what} called '{name}'.")
            return i
        obj = mujoco.mjtObj
        self.lin_vel_site = named(obj.mjOBJ_SITE, cfg.lin_vel_site, "site") if cfg.lin_vel_site else -1
        self.ang_vel_site = named(obj.mjOBJ_SITE, cfg.ang_vel_site, "site") if cfg.ang_vel_site else -1
        self.push_body = named(obj.mjOBJ_BODY, cfg.push_body, "body") if cfg.push_body else self.base
        self.fall_body = named(obj.mjOBJ_BODY, cfg.fall_body, "body") if cfg.fall_body else self.base
        self.key = named(obj.mjOBJ_KEY, cfg.keyframe, "keyframe") if cfg.keyframe else -1
        # joints a term reads: their addresses, and the angle that counts as zero
        start = m.key_qpos[self.key] if self.key >= 0 else m.qpos0
        self.term_adr = {}
        for i, (names, default) in cfg.term_joints.items():
            ids = [named(obj.mjOBJ_JOINT, n, "joint") for n in names]
            q = np.array([m.jnt_qposadr[j] for j in ids])
            self.term_adr[i] = (q, np.array([m.jnt_dofadr[j] for j in ids]), np.array(default) if default is not None else start[q].copy())
        self.base_qpos = m.jnt_qposadr[jid]                # 7 numbers: x y z + quaternion
        self.base_dof = m.jnt_dofadr[jid]                  # 6 numbers: linear vel, then angular vel
        self.qadr, self.dadr, self.act = [], [], []
        for name in cfg.joint_names:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j < 0:
                raise ValueError(f"Joint '{name}' (action.joints in the YAML) is not in the model.")
            acts = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == j]
            if len(acts) != 1:
                raise ValueError(f"Joint '{name}' needs exactly one actuator, found {len(acts)}.")
            a = acts[0]
            servo = m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_NONE and not (
                m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and m.actuator_biasprm[a, 1] == 0)
            if not servo:
                raise ValueError(f"Joint '{name}' is driven by a torque or velocity motor, but fallcheck sends a target angle "
                                 "(default + scale * action) to it. Give the model position actuators "
                                 "(<position joint=... kp=... kv=...>) with the gains used in training, or run "
                                 "`fallcheck import deploy.yaml`, which writes such a model.")
            self.qadr.append(m.jnt_qposadr[j]); self.dadr.append(m.jnt_dofadr[j]); self.act.append(acts[0])
        planes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
        if not planes:
            raise ValueError("Model needs a plane geom as the floor.")
        self.floor = planes[0]
        self.floor_pairs = (m.pair_geom1 == planes[0]) | (m.pair_geom2 == planes[0])
        self.qadr, self.dadr, self.act = map(np.array, (self.qadr, self.dadr, self.act))

    # ---------- the test box applied to the model ----------
    def _apply_conditions(self, c: Conditions):
        m, o = self.model, self._orig
        # Floor friction (sliding). MuJoCo uses the LARGER friction of the two touching geoms (or the one with
        # the higher priority), so a robot foot with friction 0.8 would silently override a floor value of 0.5.
        # So every geom that can touch the floor gets the sampled coefficient, and it is the contact's friction.
        m.geom_friction[:] = o["geom_friction"]
        f = self.floor
        touches_floor = ((m.geom_contype & m.geom_conaffinity[f]) | (m.geom_conaffinity & m.geom_contype[f])) != 0
        m.geom_friction[touches_floor, 0] = c.friction
        m.geom_friction[f, 0] = c.friction
        m.pair_friction[:] = o["pair_friction"]                  # explicit contact pairs ignore the geoms' friction
        m.pair_friction[self.floor_pairs, 0:2] = c.friction
        # Slope: tilt the floor plane about the world Y axis; the robot starts aligned with it.
        a = math.radians(c.slope_deg)
        m.geom_quat[:] = o["geom_quat"]
        m.geom_quat[self.floor] = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]
        # Payload: extra mass on the torso; inertia scaled by the same ratio (a simple approximation).
        m.body_mass[:] = o["body_mass"]
        m.body_inertia[:] = o["body_inertia"]
        ratio = (o["body_mass"][self.base] + c.payload_kg) / o["body_mass"][self.base]
        m.body_mass[self.base] *= ratio
        m.body_inertia[self.base] *= ratio
        # Motor weakness: every actuator output (gain, damping, torque limit) is multiplied by (1 - loss).
        s = 1.0 - c.motor_weakness_pct / 100.0
        m.actuator_gainprm[:] = o["actuator_gainprm"]; m.actuator_gainprm[:, 0] *= s
        m.actuator_biasprm[:] = o["actuator_biasprm"]; m.actuator_biasprm[:, 1:3] *= s
        m.actuator_forcerange[:] = o["actuator_forcerange"] * s
        m.jnt_actfrcrange[:] = o["jnt_actfrcrange"] * s       # some models write the torque limit on the joint instead
        self.normal = np.array([math.sin(a), 0.0, math.cos(a)])  # ground "up" direction

    # ---------- episode control ----------
    def reset(self, c: Conditions, sim_seed: int) -> np.ndarray:
        self.cond = c
        self._apply_conditions(c)
        m, d, cfg = self.model, self.data, self.cfg
        if self.key >= 0:                                  # joints the policy does not drive are held where the keyframe has them
            mujoco.mj_resetDataKeyframe(m, d, self.key)
            d.qvel[:] = 0
        else:
            mujoco.mj_resetData(m, d)
        rng = np.random.default_rng(sim_seed)              # the simulator's own random stream
        q = self.default + rng.uniform(-cfg.init_noise_rad, cfg.init_noise_rad, cfg.n_actions)
        a = math.radians(c.slope_deg)
        d.qpos[self.base_qpos:self.base_qpos + 3] = cfg.init_height * self.normal
        d.qpos[self.base_qpos + 3:self.base_qpos + 7] = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]
        d.qpos[self.qadr] = q
        d.ctrl[self.act] = self.default
        with _quiet():
            mujoco.mj_forward(m, d)
        self.k = 0                                         # control steps taken so far
        self.last_action = np.zeros(cfg.n_actions)
        # The push: a world-horizontal force held constant during each control step in which it is "on".
        yaw = math.radians(c.push_yaw_deg)
        self.push_dir = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        self.push_force = c.push_impulse / cfg.push_window_s   # N, so force * window = requested impulse
        self.delivered = 0.0
        self.phase = self._first_phase()
        # Delays: earlier true readings, and actions not yet applied. Before the start, the first reading and no action.
        self._sensed = deque([self._frame()] * cfg.obs_delay, maxlen=cfg.obs_delay)
        self._pending = deque([np.zeros(cfg.n_actions)] * cfg.action_delay)
        # Earlier steps, for policies that see a history. At the start every one of them is the first observation.
        keep = max(self.cfg.history, default=1) - 1
        self._past = deque([self._frame()] * keep, maxlen=keep)
        return self.observe()

    def _standing(self) -> bool:
        return bool(self.cfg.command) and float(np.linalg.norm(self.cfg.command)) < 0.1

    def _first_phase(self) -> np.ndarray:
        """The walking clock: left and right legs half a cycle apart; both held at pi when told to stand."""
        return np.array([math.pi, math.pi] if self._standing() else [0.0, math.pi])

    def _gait_phase(self) -> np.ndarray:
        period = self.cfg.gait_period_s
        if not period:                                     # two legs: cos, cos, sin, sin
            return np.concatenate([np.cos(self.phase), np.sin(self.phase)])
        cmd = (list(self.cfg.command) + [0.0, 0.0, 0.0])[:3]     # one clock, as mjlab builds it: sin, cos
        if self.cfg.command and math.hypot(cmd[0], cmd[1]) + abs(cmd[2]) <= 0.1:
            return np.zeros(2)                             # told to stand
        angle = 2 * math.pi * ((self.k * self.dt) % period / period)
        return np.array([math.sin(angle), math.cos(angle)])

    def _site_velocity(self, site: int) -> np.ndarray:
        res = np.zeros(6)                                  # angular then linear, in the site's own frame
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site, res, 1)
        return res

    def observe(self) -> np.ndarray:
        """What the policy gets now: each term's newest value, with the earlier steps it asks for (see config.HISTORY)."""
        cfg = self.cfg
        now = self._seen(self._frame())
        if not self._past.maxlen:
            return np.concatenate(now).astype(np.float32)
        steps = [*self._past, now]                          # oldest first
        order = []
        for i in range(len(cfg.obs_terms)):
            mine = [frame[i] for frame in steps[-cfg.steps(i):]]
            order.append(mine[::-1] if cfg.newest_first else mine)
        if cfg.by_frame:
            return np.concatenate([part for frame in zip(*order) for part in frame]).astype(np.float32)
        return np.concatenate([part for mine in order for part in mine]).astype(np.float32)

    def _seen(self, now: list) -> list:
        """The step's observation as the policy gets it: the sensor terms from `delay.observation_steps` ago."""
        if not self._sensed:
            return now
        return [old if name in SENSED else new for (name, _), old, new in zip(self.cfg.obs_terms, self._sensed[0], now)]

    def _frame(self) -> list:
        """One step's observation, term by term, scaled."""
        d = self.data
        R = d.xmat[self.base].reshape(3, 3)                # body -> world rotation
        if self.lin_vel_site >= 0:       # velocity of that site, in the site's own frame (what an IMU velocimeter reads)
            lin = self._site_velocity(self.lin_vel_site)[3:6]
        else:                            # velocity of the base body's origin, in the body frame
            lin = R.T @ d.qvel[self.base_dof:self.base_dof + 3]
        parts = {
            "base_lin_vel": lin,
            "base_ang_vel": (self._site_velocity(self.ang_vel_site)[0:3] if self.ang_vel_site >= 0
                             else d.qvel[self.base_dof + 3:self.base_dof + 6]),   # already in the body frame
            "projected_gravity": R.T @ GRAVITY_DIR,                          # world down, seen from the body
            "joint_pos": d.qpos[self.qadr] - self.default,
            "joint_vel": d.qvel[self.dadr],
            "last_action": self.last_action,
            "command": np.asarray(self.cfg.command, dtype=np.float64),     # constant, set in the YAML (0 = stand still)
            "gait_phase": self._gait_phase(),
        }
        out = []
        for i, (n, s) in enumerate(self.cfg.obs_terms):
            if i in self.term_adr:                        # this term names its own joints
                q, v, zero = self.term_adr[i]
                out.append((d.qpos[q] - zero if n == "joint_pos" else d.qvel[v]) * s)
            else:
                out.append(parts[n] * s)
        return out

    def step(self, action: np.ndarray) -> np.ndarray:
        d, cfg = self.data, self.cfg
        if self._past.maxlen or self._sensed.maxlen:        # remember this step before the action changes anything
            true = self._frame()
            if self._past.maxlen:
                self._past.append(self._seen(true))
            if self._sensed.maxlen:
                self._sensed.append(true)
        self.last_action = np.asarray(action, dtype=np.float64)
        self._pending.append(self.last_action)
        applied = self._pending.popleft()                   # the action from `delay.action_steps` ago
        d.ctrl[self.act] = self.default + self.action_scale * applied
        # Is the push on? Decided ONCE per control step, from the time this step starts.
        # So the delivered impulse is (number of "on" steps) * dt * force, not exactly the request.
        t = self.k * self.dt
        on = self.cond.push_time <= t < self.cond.push_time + cfg.push_window_s
        d.xfrc_applied[self.push_body, :3] = self.push_force * self.push_dir if on else 0.0
        if on:
            self.delivered += self.push_force * self.dt
        with _quiet():
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)
        self.k += 1
        if self.cfg.gait_freq_hz and not self._standing():
            self.phase = np.fmod(self.phase + 2 * math.pi * self.dt * self.cfg.gait_freq_hz + math.pi, 2 * math.pi) - math.pi
        return self.observe()

    def blew_up(self) -> bool:
        d = self.data
        if any(d.warning[int(w)].number for w in BLOWN):
            return True
        return not (np.abs(d.qpos).max() < mujoco.mjMAXVAL and np.abs(d.qvel).max() < mujoco.mjMAXVAL)   # NaN fails too

    # ---------- the fall rule ----------
    def tilt_deg(self) -> float:
        up = self.data.xmat[self.fall_body].reshape(3, 3)[:, 2]          # torso's own "up" axis in the world
        return math.degrees(math.acos(float(np.clip(up @ self.normal, -1.0, 1.0))))

    def height(self) -> float:
        """Torso height above the (possibly sloped) ground, measured along the ground normal."""
        return float(self.data.xpos[self.base] @ self.normal)

    def is_down(self) -> bool:
        return self.tilt_deg() > self.cfg.fall_tilt_deg or self.height() < self.cfg.fall_min_height

    def state_hash(self) -> str:
        return hashlib.sha256(self.data.qpos.tobytes()).hexdigest()[:16]


def run_episode(env: Env, policy, c: Conditions, sim_seed: int, policy_seed: int,
                on_step=None) -> RunResult:
    """Run one episode. `policy(obs) -> action`. `on_step(env)` is called after every control step
    (the replay uses it to draw frames). Stops early once a fall has lasted the grace period."""
    cfg = env.cfg
    obs = env.reset(c, sim_seed)
    rng = np.random.default_rng(policy_seed)                # the policy's own random stream
    down_since = None                                       # step index where the current "down" streak began
    fall_step, max_tilt, blown = None, 0.0, False
    for i in range(env.n_steps):
        action = np.asarray(policy(obs), dtype=np.float64)
        if action.shape != (cfg.n_actions,):
            raise ValueError(f"Policy returned {action.shape}, expected ({cfg.n_actions},) "
                             f"(one value per joint in action.joints).")
        check_finite(action, f" at {i * env.dt:.2f} s of an episode")
        if cfg.policy_noise_std > 0:
            action = action + rng.normal(0.0, cfg.policy_noise_std, action.shape)
        obs = env.step(action)
        if env.blew_up():                                   # the state now means nothing: stop, and never call it "up"
            blown, fall_step = True, i if down_since is None else down_since
            break
        max_tilt = max(max_tilt, env.tilt_deg())
        if on_step is not None:
            on_step(env)
        if env.is_down():
            if down_since is None:
                down_since = i
            if i - down_since + 1 >= env.grace_steps:       # down for the whole grace period: a real fall
                fall_step = down_since
                break
        else:
            down_since = None
    return RunResult(
        fell=fall_step is not None,
        fall_time=None if fall_step is None else (fall_step + 1) * env.dt,   # time at the end of the first "down" step
        max_tilt_deg=max_tilt, requested_impulse=c.push_impulse, delivered_impulse=env.delivered,
        steps=env.k, final_hash=env.state_hash(), blew_up=blown)
