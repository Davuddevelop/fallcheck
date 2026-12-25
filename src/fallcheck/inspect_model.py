# `fallcheck inspect`: reads a MuJoCo model and tells you what you need to write the obs.yaml for it
# (the base body, the joints with their actuators and default angles, the control rates that fit),
# and can write a starter obs.yaml. It never guesses silently: what it cannot know, it says.
from __future__ import annotations

import mujoco
import numpy as np

STARTER_TERMS = [("base_ang_vel", 0.25), ("projected_gravity", 1.0), ("joint_pos", 1.0),
                 ("joint_vel", 0.05), ("last_action", 1.0)]


def inspect_model(path: str) -> dict:
    """Return a plain dict describing the model; raises ValueError if it cannot work with fallcheck."""
    m = mujoco.MjModel.from_xml_path(path)
    # A floating base is a body with exactly one free joint.
    bases = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)
             if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    if not bases:
        raise ValueError("No body with a free joint (a floating base) was found, so fallcheck cannot use this model.")
    # Default angles: the first keyframe if the model has one (Menagerie robots call it "home"), else qpos0.
    q = m.key_qpos[0] if m.nkey > 0 else m.qpos0
    source = "keyframe " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, 0) or "0") if m.nkey > 0 else "the model's qpos0"
    joints = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        acts = [a for a in range(m.nu) if m.actuator_trnid[a, 0] == j]
        joints.append({"name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j),
                       "actuators": len(acts), "default": float(q[m.jnt_qposadr[j]])})
    has_floor = any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in range(m.ngeom))
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bases[0])
    height = float(q[m.jnt_qposadr[m.body_jntadr[base_id]] + 2])
    rates = [r for r in (25, 30, 40, 50, 60, 100) if abs(1 / (r * m.opt.timestep) - round(1 / (r * m.opt.timestep))) < 1e-6]
    return {"bases": bases, "joints": joints, "has_floor": has_floor, "timestep": float(m.opt.timestep),
            "rates": rates, "base_height": height, "default_source": source}


ZERO_DEFAULTS = ("WARNING: every default angle is 0. If your policy was trained around a standing pose (bent knees), these are "
                 "wrong and the robot will fall whatever else is right. Copy default_joint_pos from your training config.")


def all_zero(angles) -> bool:
    angles = list(angles)
    return bool(angles) and all(abs(float(a)) < 1e-9 for a in angles)


def describe(info: dict) -> str:
    ok = [j for j in info["joints"] if j["actuators"] == 1]
    bad = [j for j in info["joints"] if j["actuators"] != 1]
    out = [f"floating base body: {', '.join(info['bases'])}" + ("   (several found: pick the robot's trunk)" if len(info["bases"]) > 1 else ""),
           f"start height of the base in the model: {info['base_height']:.3f} m",
           f"floor plane: {'yes' if info['has_floor'] else 'NO - fallcheck needs a plane geom as the floor'}",
           f"physics timestep: {info['timestep']} s; control rates that fit it: {info['rates'] or 'none of the usual ones'} Hz",
           f"joints with exactly one actuator ({len(ok)}), default angle from {info['default_source']}:"]
    out += [f"  {j['name']}: {j['default']:.3f}" for j in ok]
    if bad:
        out.append("joints fallcheck cannot drive (need exactly one actuator): " + ", ".join(f"{j['name']} ({j['actuators']})" for j in bad))
    if all_zero(j["default"] for j in ok):
        out.append(ZERO_DEFAULTS)
    out.append("Joint order above is the MODEL's order. Your policy's output order may differ: reorder the joints in obs.yaml to match it, "
                "then set action.confirmed_order: true (a starter file will not run until you do).")
    return "\n".join(out)


def starter_yaml(info: dict) -> str:
    ok = [j for j in info["joints"] if j["actuators"] == 1]
    if not ok:
        raise ValueError("No joint with exactly one actuator was found, so there is nothing for the policy to drive.")
    lines = ["# Starter layout written by `fallcheck inspect`. Check every line against how YOUR policy was trained:",
             "# the observation terms and scales, the joint ORDER, the action scale and the control rate.",
             "robot:", f"  base_body: {info['bases'][0]}", f"  init_height: {info['base_height'] + 0.01:.3f}",
             "", "observation:"]
    lines += [f"  - {{term: {n}, scale: {s}}}" for n, s in STARTER_TERMS]
    lines += ["# If your policy sees the last few steps of each term (for example 5), add:  history: {steps: 5}"]
    lines += ["", "action:", "  scale: 0.25",
              "  confirmed_order: false   # fallcheck will not run until this is true: check the joint order below matches your policy",
              "  joints:"] + [f"    {j['name']}: {round(j['default'], 4)}" for j in ok]
    if all_zero(j["default"] for j in ok):
        at = lines.index("  joints:")
        lines.insert(at, "  # " + ZERO_DEFAULTS)
    rate = 50 if 50 in info['rates'] else (info['rates'] or [50])[0]
    lines += ["", "control:", f"  rate_hz: {rate}"]
    lines += ["", "push:", f"  window_s: {max(1, round(0.05 * rate)) / rate:g}   # whole control steps, so the push applied equals the push requested"]
    return "\n".join(lines) + "\n"
