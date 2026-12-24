# `fallcheck import deploy.yaml` or `fallcheck import policy.onnx`: turn what training wrote down into an obs.yaml and a
# copy of the robot model with that policy's motor gains. Two sources: the deploy.yaml a Unitree-style controller reads
# (unitree_rl_lab, unitree_rl_mjlab), or the notes mjlab stores inside the .onnx file itself (see read_onnx).
#
# How those files store joints (unitree_rl_lab, utils/export_deploy_cfg.py):
#   joint_ids_map[i]    the motor number of the policy's joint i
#   stiffness, damping  in MOTOR order
#   default_joint_pos, action scale and offset, observation scales   in the POLICY's order
#   observations        in the order the policy gets them; history_length is the past steps of a term (use_gym_history:
#                       frame by frame instead of term by term), as in their deploy/include/isaaclab/manager
# Anything this file cannot express faithfully is refused with the reason, never guessed.
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .config import read_yaml

# Motor order of the Unitree quadrupeds (Go1, Go2, A1, B2): FR, FL, RR, RL, each hip, thigh, calf.
UNITREE_QUAD = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")]
# Motor order of the Unitree G1 with 29 joints: left leg, right leg, waist, left arm, right arm.
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
UNITREE_G1_29 = ([f"{side}_{part}_joint" for side in ("left", "right") for part in _LEG]
                 + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
                 + [f"{side}_{part}_joint" for side in ("left", "right") for part in _ARM])
TERMS = {"base_ang_vel": "base_ang_vel", "base_lin_vel": "base_lin_vel", "projected_gravity": "projected_gravity",
         "velocity_commands": "command", "joint_pos_rel": "joint_pos", "joint_vel_rel": "joint_vel", "last_action": "last_action",
         "gait_phase": "gait_phase"}


class _Loader(yaml.SafeLoader):
    """These files carry Python object tags from training. They are ignored, never constructed."""


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


def _one(value, what: str) -> float:
    values = np.atleast_1d(np.asarray(value, dtype=float))
    if not np.allclose(values, values[0]):
        raise ValueError(f"{what} differs between joints ({sorted(set(values.tolist()))}); fallcheck supports one value only.")
    return float(values[0])


def read_deploy(path: str, motor_order: list | None = None) -> dict:
    try:
        return _read_deploy(path, motor_order)
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as e:       # a shape not foreseen below
        raise ValueError(f"{path}: an entry is missing or has the wrong form ({type(e).__name__}: {e}).") from e


def _read_deploy(path: str, motor_order: list | None) -> dict:
    doc = read_yaml(path, _Loader)
    need = ("joint_ids_map", "stiffness", "damping", "default_joint_pos", "actions", "observations", "step_dt")
    missing = [k for k in need if not isinstance(doc, dict) or k not in doc]
    if missing:
        raise ValueError(f"{path} does not look like a deploy.yaml: missing {', '.join(missing)}.")
    empty = [k for k in need if doc[k] is None]
    if empty:
        raise ValueError(f"{path}: {', '.join(empty)} is empty.")
    for key, kind, what in (("actions", dict, "a section"), ("observations", dict, "a section"), ("joint_ids_map", list, "a list"),
                            ("stiffness", list, "a list"), ("damping", list, "a list"), ("default_joint_pos", list, "a list")):
        if not isinstance(doc[key], kind):
            raise ValueError(f"{path}: {key} must be {what}, got {doc[key]!r}.")
    if isinstance(doc["step_dt"], bool) or not isinstance(doc["step_dt"], (int, float)) or not doc["step_dt"] > 0:
        raise ValueError(f"{path}: step_dt is the seconds between policy steps and must be more than 0, got {doc['step_dt']!r}.")
    ids = [int(i) for i in doc["joint_ids_map"]]
    order = motor_order or (UNITREE_G1_29 if len(ids) == len(UNITREE_G1_29) else UNITREE_QUAD)
    if sorted(ids) != list(range(len(order))):
        raise ValueError(f"joint_ids_map has {len(ids)} joints and the motor order known here has {len(order)}. "
                         "Give the robot's joints in motor order with --motor-order.")
    for key in ("stiffness", "damping", "default_joint_pos"):
        if len(doc[key]) != len(ids):
            raise ValueError(f"{path}: {key} has {len(doc[key])} numbers for {len(ids)} joints.")
    joints = [order[i] for i in ids]                                # policy order
    kp = {order[m]: float(v) for m, v in enumerate(doc["stiffness"])}
    kd = {order[m]: float(v) for m, v in enumerate(doc["damping"])}
    default = [float(v) for v in doc["default_joint_pos"]]

    actions = list(doc["actions"].items())
    if len(actions) != 1 or "JointPosition" not in actions[0][0]:
        raise ValueError(f"Only one joint-position action is supported; this file has {[a for a, _ in actions]}.")
    act = actions[0][1]
    if not isinstance(act, dict) or act.get("scale") is None:
        raise ValueError(f"{path}: actions.{actions[0][0]} has no scale.")
    scale = np.atleast_1d(np.asarray(act["scale"], dtype=float))
    if scale.size not in (1, len(joints)):
        raise ValueError(f"The action scale lists {scale.size} numbers for {len(joints)} joints.")
    scale = float(scale[0]) if np.allclose(scale, scale[0]) else [float(v) for v in scale]     # one, or one per joint
    offset = act.get("offset")
    if offset is not None and not np.allclose(np.asarray(offset, dtype=float), default, atol=1e-3):
        raise ValueError("The action offset is not the default stance, which fallcheck assumes it is.")

    notes, terms, history, by_frame, gait_period = [], [], [], False, None
    if order is UNITREE_G1_29:
        notes.append("29 joints: taken to be a Unitree G1, in its motor order. If yours is another robot, give --motor-order.")
    for name, spec in doc["observations"].items():
        if name == "scale_first":                       # order of scaling and clipping; fallcheck does not clip
            continue
        if name == "use_gym_history":                   # the controller's switch for frame-by-frame history
            by_frame = bool(spec)
            continue
        if name not in TERMS:
            raise ValueError(f"Observation '{name}' is not one fallcheck can build. It knows: {', '.join(TERMS)}.")
        steps = int(spec.get("history_length") or 1)                    # 0 and missing both mean the newest only
        if not 1 <= steps <= 100:
            raise ValueError(f"Observation '{name}' has history_length {spec['history_length']}; fallcheck takes 1 to 100.")
        history.append(steps)
        if name == "gait_phase":                                        # 2 numbers: sin and cos of one clock
            period = (spec.get("params") or {}).get("period")
            if not period:
                raise ValueError("Observation 'gait_phase' has no params.period, so its clock is unknown.")
            gait_period = float(period)
        clip = spec.get("clip")
        if clip and min(abs(float(clip[0])), abs(float(clip[1]))) < 100:
            notes.append(f"'{name}' is clipped to {clip} in training; fallcheck does not clip.")
        terms.append((TERMS[name], _one(spec.get("scale") if spec.get("scale") is not None else 1.0, f"The scale of '{name}'")))
    if by_frame and len(set(history)) > 1:
        raise ValueError(f"use_gym_history with a different history_length per term ({history}) is not supported.")
    if act.get("clip") and min(abs(float(v)) for pair in act["clip"] for v in pair) < 100:
        notes.append("Actions are clipped in training; fallcheck does not clip.")
    return {"joints": joints, "default": default, "kp": kp, "kd": kd, "scale": scale, "terms": terms, "history": history, "by_frame": by_frame,
            "gait_period": gait_period,
            "rate_hz": 1.0 / float(doc["step_dt"]), "notes": notes}


# The names mjlab gives its observation terms in the .onnx file, and fallcheck's for the same thing.
MJLAB_TERMS = {"base_lin_vel": "base_lin_vel", "base_ang_vel": "base_ang_vel", "projected_gravity": "projected_gravity",
               "command": "command", "joint_pos": "joint_pos", "joint_vel": "joint_vel", "actions": "last_action",
               "phase": "gait_phase"}
MJLAB_KEYS = ("joint_names", "joint_stiffness", "joint_damping", "default_joint_pos", "observation_names", "action_scale")


def _floats(key: str, parts: list, infinite: bool = False) -> list:
    try:
        values = [float(v) for v in parts]
    except ValueError:
        values = [float("nan")]
    if np.isnan(values).any() or (not infinite and np.isinf(values).any()):
        raise ValueError(f"{key} in the .onnx file should hold numbers, but reads {';'.join(parts)[:60]!r}.")
    return values


def _numbers(key: str, text: str) -> list:
    """mjlab writes lists as `1.000,2.000`, and a list inside a list as `1.000;2.000`: one entry per comma."""
    return [_floats(key, part.split(";")) for part in text.split(",")]


def read_onnx(path: str, rate_hz: float | None = None, gait_period: float | None = None) -> dict:
    """The setup mjlab stores inside an exported .onnx (mjlab: rl/exporter_utils.py). Its lists are in the order of
    `joint_names`, which is the order of the policy's outputs. Whatever the file does not say is put in `notes`."""
    import onnxruntime as ort
    if rate_hz is not None and not rate_hz > 0:
        raise ValueError(f"--rate is control steps per second and must be more than 0, got {rate_hz:g}.")
    if gait_period is not None and not gait_period > 0:
        raise ValueError(f"--gait-period is seconds per step cycle and must be more than 0, got {gait_period:g}.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Policy file not found: {path}")
    try:
        meta = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
    except Exception as e:
        first = (str(e).strip().splitlines() or [type(e).__name__])[0]
        raise ValueError(f"{path} could not be loaded as an ONNX policy (empty, cut off or not ONNX?): {first}") from e
    missing = [k for k in MJLAB_KEYS if k not in meta]
    if missing:
        raise ValueError(f"{path} does not carry the setup it was trained with (missing: {', '.join(missing)}). mjlab writes it "
                         "into the files it exports. Use the deploy.yaml from the training run, or `fallcheck inspect`.")
    joints = meta["joint_names"].split(",")

    def per_joint(key: str, single: bool = False) -> list:
        values = [v for entry in _numbers(key, meta[key]) for v in entry]
        if len(values) != len(joints) and not (single and len(values) == 1):
            raise ValueError(f"{key} has {len(values)} numbers for {len(joints)} joints in joint_names, so which joint each "
                             "belongs to is unknown (a policy that drives only some joints is not supported).")
        return values

    scale = per_joint("action_scale", single=True)
    scale = scale[0] if len(set(scale)) == 1 else scale
    default = per_joint("default_joint_pos")
    kp, kd = dict(zip(joints, per_joint("joint_stiffness"))), dict(zip(joints, per_joint("joint_damping")))

    names = meta["observation_names"].split(",")
    unknown = [n for n in names if n not in MJLAB_TERMS]
    if unknown:
        raise ValueError(f"Observation '{unknown[0]}' is not one fallcheck can build. It knows: {', '.join(MJLAB_TERMS)}.")
    if "command" in names and meta.get("command_names", "twist") != "twist":
        raise ValueError(f"The command here is '{meta['command_names']}', not a velocity command ('twist'); fallcheck cannot build it.")

    def per_term(key: str) -> list | None:
        if key not in meta:
            return None
        parts = meta[key].split(",")
        if len(parts) != len(names):
            raise ValueError(f"{key} has {len(parts)} entries for {len(names)} observation terms.")
        return [p.split(";") for p in parts]

    notes = ["The file rounds every number to 3 decimals.",
             "The policy's outputs are taken to be in the order of the file's joint_names. If training listed the action joints "
             "in its own order (preserve_order), put action.joints in that order.",
             "The file does not say whether training delayed observations or actions: none are. Add delay: to obs.yaml if it did.",
             "The file does not say whether actions were clipped: they are not clipped here.",
             "The file does not say the action offset: taken to be the default stance (mjlab's use_default_offset).",
             "The file does not say the motors' torque limits or armature: the ones in the model you gave are used."]
    scales, history = per_term("observation_terms_scale"), per_term("observation_terms_history_length")
    if scales is None:
        notes.append("The file does not say the observation scales: 1 is used for every term. Check them against your training config.")
    if history is None:
        notes.append("The file does not say whether past steps are stacked: none are. If your policy takes a history, add history: to obs.yaml.")
    terms, steps = [], []
    for i, name in enumerate(names):
        value = _one(_floats("observation_terms_scale", scales[i]), f"The scale of '{name}'") if scales else 1.0
        terms.append((MJLAB_TERMS[name], value))
        steps.append(max(1, int(_floats("observation_terms_history_length", history[i])[0])) if history else 1)      # mjlab writes 0 for "newest only"
    for name, clip in zip(names, per_term("observation_terms_clip") or []):
        if clip != [""] and min(abs(v) for v in _floats("observation_terms_clip", clip, infinite=True)) < 100:
            notes.append(f"'{name}' is clipped in training; fallcheck does not clip.")
    if "phase" in names and not gait_period:
        raise ValueError("The policy reads a walking clock ('phase') and the file does not say its period. Give it from your "
                         "training config, for example  --gait-period 0.6")
    if gait_period and "phase" not in names:
        raise ValueError("--gait-period was given, but this policy reads no walking clock.")
    if rate_hz is None:
        rate_hz = 50.0
        notes.append("The file does not say the control rate: 50 Hz is used (mjlab's velocity tasks). Change it with --rate.")
    return {"joints": joints, "default": default, "kp": kp, "kd": kd, "scale": scale, "terms": terms, "history": steps,
            "by_frame": False, "gait_period": gait_period, "rate_hz": float(rate_hz), "notes": notes}


def write_model(model: str, out: str, spec: dict, timestep: float) -> None:
    """The robot's own .xml with position motors at the policy's gains; force limits are the model's own."""
    import mujoco
    tree = ET.parse(model)
    root = tree.getroot()
    if root.find(".//include") is not None:
        raise ValueError(f"{model} includes other files. Give the robot's own .xml (for example go2.xml, not scene.xml).")
    original = mujoco.MjModel.from_xml_path(model)
    limits = {}
    for a in range(original.nu):
        name = mujoco.mj_id2name(original, mujoco.mjtObj.mjOBJ_JOINT, original.actuator_trnid[a, 0])
        joint = original.actuator_trnid[a, 0]
        found = []                                       # the limit can be written on the motor, on the joint, or both
        if original.actuator_forcelimited[a]:
            found.append(np.abs(original.actuator_forcerange[a]).max())
        elif original.actuator_ctrllimited[a] and original.actuator_biasprm[a, 1] == 0:      # a plain torque motor
            found.append(np.abs(original.actuator_ctrlrange[a]).max() * original.actuator_gear[a, 0])
        if original.jnt_actfrclimited[joint]:
            found.append(np.abs(original.jnt_actfrcrange[joint]).max())
        if found:
            limits[name] = float(min(found))
    missing = [j for j in spec["joints"] if mujoco.mj_name2id(original, mujoco.mjtObj.mjOBJ_JOINT, j) < 0]
    if missing:
        raise ValueError(f"The model has no joint named {', '.join(missing[:3])}.")

    here = os.path.dirname(os.path.abspath(model))
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    for key in ("meshdir", "texturedir", "assetdir"):               # the copy lives elsewhere
        if key in compiler.attrib or key == "meshdir":
            compiler.set(key, os.path.normpath(os.path.join(here, compiler.get(key, "."))))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(timestep))
    for joint in root.iter("joint"):
        if joint.get("damping") is not None or joint.get("name") in spec["joints"]:
            joint.set("damping", "0")                                # the motor's damping is in kv
        if joint.get("frictionloss") is not None:
            joint.set("frictionloss", "0")
    for default in root.iter("default"):
        for child in [c for c in default if c.tag in ("motor", "position", "velocity", "general")]:
            default.remove(child)
    for old in root.findall("actuator"):
        root.remove(old)
    free = [j for j in spec["joints"] if j not in limits]
    if free:                                           # some training setups set the limits in code, not in the model
        spec["notes"].append(f"{len(free)} motors have no torque limit in this model (for example {free[0]}), so they are unlimited here: "
                             "add the limits from your training config, or use a model that has them.")
    bare = [j for j in spec["joints"] if original.dof_armature[original.joint(j).dofadr[0]] == 0]
    if bare:                                           # the rotor's inertia: stiff gains often blow up without it
        spec["notes"].append(f"{len(bare)} driven joints have no armature (motor inertia) in this model, so the simulation may be "
                             "unstable: add it from your training config, or use a model that has it.")
    actuator = ET.SubElement(root, "actuator")
    for j in spec["joints"]:
        attrs = {"name": j, "joint": j, "kp": str(spec["kp"][j]), "kv": str(spec["kd"][j])}
        if j in limits:
            attrs["forcerange"] = f"{-limits[j]} {limits[j]}"
        ET.SubElement(actuator, "position", attrs)
    for key in root.iter("key"):
        key.attrib.pop("ctrl", None)
    if not any(original.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in range(original.ngeom)):
        world = root.find("worldbody")
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.05", rgba="0.8 0.8 0.8 1")
        ET.SubElement(world, "light", pos="0 0 1.5", dir="0 0 -1", directional="true")
    tree.write(out)


def _stance(model: str, spec: dict) -> tuple[str, float | None]:
    """The free-floating body, and how high it must be for the feet to touch the floor in the default stance."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(model)
    d = mujoco.MjData(m)
    free = next((j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE), None)
    if free is None:
        raise ValueError("The model has no floating base (a free joint).")
    base = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[free])
    adr = m.jnt_qposadr[free]
    d.qpos[adr:adr + 7] = [0, 0, 1, 1, 0, 0, 0]
    for j, q in zip(spec["joints"], spec["default"]):
        d.qpos[m.joint(j).qposadr[0]] = q
    mujoco.mj_forward(m, d)
    feet = [d.geom_xpos[g][2] - m.geom_size[g][0] for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_bodyid[g] > 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    return base, (1.0 - min(feet) if feet else None)


def import_deploy(deploy: str, model: str, out_dir: str, command=(0.5, 0.0, 0.0), timestep: float = 0.005,
                  motor_order: list | None = None) -> dict:
    """Writes out_dir/model.xml and out_dir/obs.yaml. Returns their paths and notes to read."""
    return _write(read_deploy(deploy, motor_order), deploy, model, out_dir, command, timestep)


def import_onnx(policy: str, model: str, out_dir: str, command=(0.5, 0.0, 0.0), timestep: float = 0.005,
                rate_hz: float | None = None, gait_period: float | None = None) -> dict:
    """The same, from the setup stored inside the policy's .onnx file."""
    spec = read_onnx(policy, rate_hz, gait_period)
    if timestep == 0.005:
        spec["notes"].append("The file does not say the physics step: 0.005 s is used. Change it with --timestep.")
    return _write(spec, policy, model, out_dir, command, timestep)


def _imu_site(model: str, base: str) -> str:
    """The site on the trunk where mjlab's robots carry their IMU, if the model has one."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(model)
    for name in ("imu_in_pelvis", "imu"):
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        if i >= 0 and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.site_bodyid[i]) == base:
            return name
    return ""


def _write(spec: dict, source: str, model: str, out_dir: str, command, timestep: float) -> dict:
    if not timestep > 0:
        raise ValueError(f"--timestep is the physics step in seconds and must be more than 0, got {timestep:g}.")
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise ValueError(f"--out {out_dir} is a file; choose a folder name.")
    os.makedirs(out_dir, exist_ok=True)
    xml, obs = os.path.join(out_dir, "model.xml"), os.path.join(out_dir, "obs.yaml")
    write_model(model, xml, spec, timestep)
    base, height = _stance(xml, spec)
    if height is None:
        height = 0.4
        spec["notes"].append("No ball-shaped feet found, so the starting height is a guess of 0.4 m: check robot.init_height.")
    window = max(1, round(0.05 * spec["rate_hz"])) / spec["rate_hz"]
    site = ""
    if source.lower().endswith(".onnx") and any(t == "base_lin_vel" for t, _ in spec["terms"]):
        site = _imu_site(xml, base)         # mjlab measures this at the IMU, not at the trunk's origin
        spec["notes"].append(f"base_lin_vel is measured at the model's site '{site}': check that this is where training had its IMU."
                             if site else "base_lin_vel is measured at the trunk's origin: the model has no IMU site. "
                             "If training measured it at an IMU, add site: to that term.")
    lines = [f"# Written by `fallcheck import` from {os.path.basename(source)}. The test box and the fall rule are fallcheck's",
             "# defaults: change them to what matters for your robot.", "robot:", f"  base_body: {base}",
             f"  init_height: {height + 0.01:.3f}", "", "observation:"]
    for (term, scale), steps in zip(spec["terms"], spec["history"]):
        extra = f", value: {[float(v) for v in command]}" if term == "command" else ""
        extra += f", period: {spec['gait_period']:g}" if term == "gait_phase" else ""
        extra += f", site: {site}" if site and term == "base_lin_vel" else ""
        extra += f", history: {steps}" if steps > 1 else ""
        lines.append(f"  - {{term: {term}, scale: {scale:g}{extra}}}")
    if spec["by_frame"] and max(spec["history"]) > 1:
        lines += ["", "history:", "  by_frame: true          # all terms of one step together (use_gym_history)"]
    lines += ["", "action:"]
    if isinstance(spec["scale"], list):
        lines += ["  scale:                    # one per joint"] + [f"    {j}: {s:g}" for j, s in zip(spec["joints"], spec["scale"])]
    else:
        lines += [f"  scale: {spec['scale']:g}"]
    lines += ["  joints:                   # in the policy's order"]
    lines += [f"    {j}: {q:g}" for j, q in zip(spec["joints"], spec["default"])]
    lines += ["", "control:", f"  rate_hz: {spec['rate_hz']:g}", "push:", f"  window_s: {window:g}",
              "fall:", "  tilt_deg: 45.0", f"  min_height: {0.45 * height:.3f}"]
    with open(obs, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return {"model": xml, "obs": obs, "notes": spec["notes"]}


def quiet_run(model: str, obs: str, policy: str, seconds: float = 6.0) -> dict:
    """The policy with nothing done to it. If it already falls, the wiring is wrong, not the policy."""
    from .config import load_config
    from .policy import check_finite, check_policy_sizes, dry_run, load_policy
    from .sampling import Conditions
    from .sim import Env
    cfg = load_config(obs)
    env = Env(model, cfg)
    pol = load_policy(policy)
    calm = Conditions(0.0, 0.0, seconds, 0.0, 0.0, 0.8, 0.0)
    check_policy_sizes(pol, cfg)
    dry_run(env, pol, cfg, calm, 0)
    o = env.reset(calm, 0)
    start = env.data.qpos[:2].copy()
    fell = blew_up = False
    for _ in range(int(round(seconds / env.dt))):
        action = pol(o)
        check_finite(action, f" at {env.k * env.dt:.2f} s of the quiet run")
        o = env.step(action)
        if env.blew_up():
            fell = blew_up = True
            break
        fell = fell or env.is_down()
    dx, dy = env.data.qpos[:2] - start
    return {"fell": bool(fell), "blew_up": blew_up, "forward_m": float(dx), "left_m": float(dy), "seconds": seconds}
