# `fallcheck why`: the policy worked in training and falls here. Which one thing, changed, makes it walk?
#
# Nothing pushes the robot. First the policy runs as configured. If it falls, or ignores its command, the usual wiring
# mistakes are undone ONE AT A TIME (joint order, a sign, a scale, the motor gains, the physics step ...) and it runs
# again. What comes back is every single change that makes it walk, best first.
#
# A change that makes it walk is a strong hint, not proof: another change can hide the real mistake. So all of them
# are listed, and so is what was not tried.
from __future__ import annotations

import copy
import itertools
import os
import tempfile
from collections import Counter

import mujoco
import numpy as np
import yaml

from .inspect_model import ZERO_DEFAULTS, all_zero
from .config import load_config, read_yaml
from .memory import training_memory, unlike_training
from .policy import check_policy_sizes, dry_run, load_policy
from .sampling import Conditions
from .sim import Env

SECONDS, SEEDS = 5.0, 3
SCALES = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0)               # the values training code commonly uses
CALM = Conditions(0.0, 0.0, 1e9, 0.0, 0.0, 0.8, 0.0)         # flat ground, no push
NOT_TRIED = ("another number of past steps in the observation, delays longer than one step or uneven ones, a joint-velocity or action filter, a different sensor frame, "
             "contact and friction details, two mistakes far apart in kind, and the policy itself")


# ---------- one trial ----------
def _build(doc: dict, model):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "obs.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False)
        cfg = load_config(path, allow_unconfirmed=True)
    return Env(model, cfg), cfg


def trial(doc: dict, model, policy, seeds: int = SEEDS) -> dict:
    """Runs the policy undisturbed. `walks`: it never fell and moved roughly as commanded, from every starting pose."""
    env, cfg = _build(doc, model)
    steps, want = int(round(SECONDS / env.dt)), np.array((list(cfg.command) + [0, 0])[:2], dtype=float)
    up, errors, rough, nan_at, blew_up = [], [], [], None, False
    for seed in range(seeds):
        obs = env.reset(CALM, seed)
        speed, tilt, jerk, last, fell = [], [], [], None, False
        for k in range(steps):
            action = np.asarray(policy(obs), dtype=float)
            if not np.isfinite(action).all():
                fell, nan_at = True, k * env.dt
                break
            obs = env.step(action)
            rot = env.data.xmat[env.base].reshape(3, 3)
            speed.append((rot.T @ env.data.qvel[env.base_dof:env.base_dof + 3])[:2])
            tilt.append(env.tilt_deg())
            if last is not None:
                jerk.append(np.abs(action - last).mean())
            last = action
            blew_up = blew_up or env.blew_up()
            if blew_up or env.is_down():
                fell = True
                break
        up.append((k + 1) * env.dt if fell else SECONDS)
        settled = speed[int(1.0 / env.dt):] or [np.full(2, 9.0)]
        errors.append(float(np.linalg.norm(np.mean(settled, axis=0) - want)))
        rough.append(float(np.mean(tilt or [90])) / 90 + 0.1 * float(np.mean(jerk or [9])))
        if fell:
            break                                            # one fall is enough to say it does not walk
    stood = len(up) == seeds and min(up) >= SECONDS
    err = max(errors)
    ok = stood and (not cfg.command or err <= max(0.5 * float(np.linalg.norm(want)), 0.15))
    return {"walks": ok, "stood": stood, "nan_at": nan_at, "blew_up": blew_up, "up_s": min(up), "speed_error": err, "score": err + float(np.mean(rough))}


# ---------- what to undo ----------
def _limbs(model, joints: list) -> list:
    """The driven joints grouped by limb: by the first body below the trunk that carries them."""
    free = next(int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE)
    groups: dict = {}
    for name in joints:
        b = int(model.jnt_bodyid[model.joint(name).id])
        while int(model.body_parentid[b]) not in (free, 0):
            b = int(model.body_parentid[b])
        groups.setdefault(b, []).append(name)
    return list(groups.values())


def _orders(model, joints: list) -> dict:
    """Joint orders that simulators and training code really use: {order: what it is called}."""
    ids = {n: model.joint(n).id for n in joints}

    def depth(name):
        b, d = int(model.jnt_bodyid[ids[name]]), 0
        while b:
            b, d = int(model.body_parentid[b]), d + 1
        return d

    by_model = sorted(joints, key=lambda n: ids[n])
    found = {tuple(by_model): "the model's own order (limb by limb)",
             tuple(sorted(by_model, key=depth)): "by depth: first joint of every limb, then the second ... (Isaac Lab with PhysX)"}
    motors = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0]) for a in range(model.nu)]
    found.setdefault(tuple(n for n in motors if n in ids), "the order of the model's motors")
    limbs = _limbs(model, by_model)
    if 2 <= len(limbs) <= 4 and len({len(x) for x in limbs}) == 1:
        for p in itertools.permutations(limbs):
            legs = ", ".join(x[0].split("_")[0] for x in p)
            found.setdefault(tuple(n for x in p for n in x), f"limb by limb: {legs}")
            found.setdefault(tuple(n for row in zip(*p) for n in row), f"by joint type, limbs in the order {legs}")
    found.pop(tuple(joints), None)
    return {o: name for o, name in found.items() if len(o) == len(joints)}


def _changes(doc: dict, model) -> list:
    """(kind, what to change in words, function on the config, function on the model)."""
    out = []
    add = lambda kind, words, on_doc=None, on_model=None: out.append((kind, words, on_doc, on_model))
    joints = doc["action"]["joints"]
    if isinstance(doc["action"]["scale"], list):           # one per joint: keep each with its joint when the order changes
        doc = copy.deepcopy(doc)
        doc["action"]["scale"] = dict(zip(joints, doc["action"]["scale"]))

    for order, name in _orders(model, list(joints)).items():
        def reorder(d, order=order):
            old = d["action"]["joints"]
            if isinstance(d["action"]["scale"], list):
                d["action"]["scale"] = dict(zip(old, d["action"]["scale"]))
            d["action"]["joints"] = {n: old[n] for n in order}
        add("joint order", f"list action.joints in this order instead, {name}: {', '.join(order)}", reorder)

    terms = doc["observation"]
    for i, t in enumerate(terms):
        now = float(t.get("scale", 1.0))
        def rescale(d, i=i, s=None):
            d["observation"][i]["scale"] = s
        add("sign", f"flip the sign of {t['term']}", lambda d, i=i, s=-now: rescale(d, i, s))
        for s in SCALES:
            if abs(s - now) > 1e-9 and t["term"] != "gait_phase":
                add("observation scale", f"{t['term']}: scale {now:g} -> {s:g}", lambda d, i=i, s=s: rescale(d, i, s))
        if t["term"] == "joint_pos" and "joints" not in t:
            def absolute(d, i=i):
                d["observation"][i]["joints"] = {n: 0.0 for n in d["action"]["joints"]}
            add("observation meaning", "joint_pos: give the angles as they are, not minus the default stance", absolute)
    for i, j in itertools.combinations(range(len(terms)), 2):
        def swap(d, i=i, j=j):
            o = d["observation"]
            o[i], o[j] = o[j], o[i]
        add("observation order", f"swap {terms[i]['term']} and {terms[j]['term']}", swap)

    past = doc.get("history") or {}
    if past.get("steps", 1) > 1 or any(t.get("history", 1) > 1 for t in terms):
        for key, on, off in (("newest_first", "newest step first", "oldest step first"),
                             ("by_frame", "frame by frame (all terms of one step together)", "term by term (all steps of one term together)")):
            def turn(d, key=key, value=not past.get(key, False)):
                d["history"] = {**(d.get("history") or {}), key: value}
            add("history layout", f"history: {key} {str(not past.get(key, False)).lower()}, that is {off if past.get(key) else on}", turn)

    late = doc.get("delay") or {}
    ms = 1000 / float((doc.get("control") or {}).get("rate_hz", 50.0))
    for key, what in (("observation_steps", "sensor readings reach the policy"), ("action_steps", "actions reach the motors")):
        have = late.get(key, 0)
        def delay(d, key=key, value=0 if have else 1):
            d["delay"] = {**(d.get("delay") or {}), key: value}
        add("delay", f"delay.{key} {have} -> 0: no delay before {what}" if have else
            f"delay.{key} 0 -> 1: {what} one control step ({ms:g} ms) late", delay)

    now = doc["action"]["scale"]
    if isinstance(now, dict) and len(set(now.values())) > 1:           # one per joint: all together, or one for all
        for f in (0.25, 0.5, 2.0, 4.0):
            add("action scale", f"every joint's action scale x {f:g}",
                lambda d, f=f: d["action"].update(scale={j: float(v) * f for j, v in now.items()}))
        for s in SCALES:
            add("action scale", f"action scale {s:g} for every joint, not one per joint", lambda d, s=s: d["action"].update(scale=s))
    else:
        now = float(next(iter(now.values())) if isinstance(now, dict) else now)
        for s in SCALES:
            if abs(s - now) > 1e-9:
                add("action scale", f"action scale {now:g} -> {s:g}", lambda d, s=s: d["action"].update(scale=s))

    driven = [a for a in range(model.nu)
              if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0]) in joints]
    dofs = [int(model.jnt_dofadr[model.joint(n).id]) for n in joints]
    for f in (0.25, 0.5, 2.0, 4.0):
        def stiff(m, f=f):
            m.actuator_gainprm[driven, 0] *= f
            m.actuator_biasprm[driven, 1] *= f
        def damp(m, f=f):
            m.actuator_biasprm[driven, 2] *= f
        add("motor gains", f"motor stiffness (kp) x {f:g}", None, stiff)
        if model.actuator_biasprm[driven, 2].any():
            add("motor gains", f"motor damping (kv) x {f:g}", None, damp)
    if model.dof_damping[dofs].any():
        add("joint friction", "remove the joints' own damping (it is added on top of the motor's)", None,
            lambda m: m.dof_damping.__setitem__(dofs, 0.0))
    if model.dof_frictionloss[dofs].any():
        add("joint friction", "remove the joints' dry friction", None, lambda m: m.dof_frictionloss.__setitem__(dofs, 0.0))
    if not np.allclose(model.dof_armature[dofs], 0.01):
        add("joint inertia", "joint armature -> 0.01", None, lambda m: m.dof_armature.__setitem__(dofs, 0.01))
    rate = float((doc.get("control") or {}).get("rate_hz", 50.0))
    for step in (0.001, 0.002, 0.004, 0.005):
        ratio = 1.0 / rate / step
        if abs(step - model.opt.timestep) > 1e-9 and abs(ratio - round(ratio)) < 1e-6:
            add("physics step", f"physics step {model.opt.timestep:g} -> {step:g} s", None,
                lambda m, step=step: setattr(m.opt, "timestep", step))
    for hz in (25.0, 50.0, 100.0):
        ratio = 1.0 / hz / model.opt.timestep
        if hz != rate and abs(ratio - round(ratio)) < 1e-6:
            add("control rate", f"control rate {rate:g} -> {hz:g} Hz", lambda d, hz=hz: d.setdefault("control", {}).update(rate_hz=hz))
    return out


# ---------- the search ----------
def find_why(model_path: str, policy_path: str, obs: str, progress=None) -> dict:
    load_config(obs, allow_unconfirmed=True)             # mistakes are reported against the user's file, not a temporary copy
    doc = read_yaml(obs)
    model, policy = mujoco.MjModel.from_xml_path(model_path), load_policy(policy_path)
    env, cfg = _build(doc, copy.deepcopy(model))           # a layout that does not fit the policy is said so, as `run` does
    check_policy_sizes(policy, cfg)
    dry_run(env, policy, cfg, CALM, 0)
    as_is = trial(doc, copy.deepcopy(model), policy)
    out = {"zero_defaults": all_zero(doc["action"]["joints"].values()), "as_is": as_is, "tried": 0, "kinds": {}, "fixes": [], "memory": None}
    stored = training_memory(policy_path)
    if stored:
        env, cfg = _build(doc, copy.deepcopy(model))
        out["memory"] = unlike_training(env, cfg, policy, CALM, stored)
    if as_is["walks"]:
        return out
    changes = _changes(doc, model)
    out["kinds"] = dict(Counter(c[0] for c in changes))
    for kind, words, on_doc, on_model in changes:
        d, m = copy.deepcopy(doc), copy.deepcopy(model)
        if on_doc:
            on_doc(d)
        if on_model:
            on_model(m)
        try:
            r = trial(d, m, policy)
        except ValueError:                                   # this change does not fit the policy: not a candidate
            continue
        out["tried"] += 1
        if r["walks"]:
            out["fixes"].append({"kind": kind, "change": words, **r})
        if progress:
            progress(out["tried"], len(changes))
    out["fixes"].sort(key=lambda r: r["score"])
    return out


def _memory_lines(r: dict) -> list:
    """What the averages stored in the policy say. Nothing when the policy carries none, or nothing stands out."""
    found = r.get("memory")
    if not found:
        return []
    when = "before anything has moved" if found[0]["start"] else "in the first moments"
    lines = ["", f"Unlike training: the policy file remembers what its inputs looked like, and {when} these do not match:"]
    for f in found:
        mean, std = f["training"]
        lines.append(f"  {f['term']}: for example input {f['at']} is {f['here']:+.2f} here, and was {mean:+.2f} (spread {std:.2f}) in training")
    return lines + ["Check its sign, scale, place in the list and meaning." if len(found) == 1 else
                    "Check their signs, scales, places in the list and meaning."]


def _zero_lines(r: dict) -> list:
    return ["", ZERO_DEFAULTS + " `why` cannot guess them, so check this before the list below."] if r.get("zero_defaults") else []


def describe(r: dict, command: str = "") -> str:
    a = r["as_is"]
    memory = _memory_lines(r)
    if a["walks"] and memory:
        return "\n".join(["With nothing done to it, it stays up and moves about as commanded. Even so:"] + memory)
    if a["walks"]:
        return ("With nothing done to it, it stays up and moves about as commanded, so there is nothing to undo.\n"
                "That does not prove the wiring: some mistakes only show when the robot is pushed (docs/why.md).\n"
                "Next: `fallcheck run` pushes it, to see how often it falls.")
    first = (f"With nothing done to it, it stays up but does not move as commanded (off by {a['speed_error']:.2f} m/s)." if a["stood"]
             else f"With nothing done to it, the policy returns NaN or inf after {a['nan_at']:.2f} s: check the export and the observation scales." if a.get("nan_at") is not None
             else f"With nothing done to it, the simulation blows up (NaN or huge values) within {a['up_s']:.2f} s: check the model, its motor gains and the physics step." if a.get("blew_up")
             else f"With nothing done to it, it falls after {a['up_s']:.2f} s. That is not about robustness: something is wired differently from training.")
    lines = [first, *_zero_lines(r),
             f"Tried {r['tried']} single changes: " + ", ".join(f"{n} {k}" for k, n in r["kinds"].items()) + "."]
    if not r["fixes"]:
        lines += ["", "None of them makes it walk. Either two things are wrong at once, or it is something this cannot try:",
                  f"  {NOT_TRIED}."]
        return "\n".join(lines + memory)
    n = len(r["fixes"])
    lines += ["", "One change makes it walk:" if n == 1 else f"{n} different single changes make it walk, the smoothest walk first:"]
    lines += [f"  {i}. [{f['kind']}] {f['change']}" for i, f in enumerate(r["fixes"][:8], 1)]
    if n > 8:
        lines.append(f"  ... and {n - 8} more")
    lines += memory
    lines += ["", "This is a strong hint, not proof: one change can hide another mistake. Check it against your training config."]
    return "\n".join(lines)
