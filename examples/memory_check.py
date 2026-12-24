"""How the "unlike training" table in docs/why.md was measured: break three public policies that carry their training
averages, one mistake at a time, and see whether the check names an input that the mistake touched.

    python examples/go2/setup.py; python examples/g1/setup.py; python examples/playground_go1/fetch.py
    python examples/memory_check.py          (a few seconds)
"""
import copy
import os
import sys

import mujoco
import yaml

from fallcheck.memory import training_memory, unlike_training
from fallcheck.policy import load_policy
from fallcheck.why import CALM, _build

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ROBOTS = {"Go2": ("go2/third_party/menagerie/unitree_go2/fallcheck_old.xml", "go2/third_party/old/policy.onnx", "go2/obs_old.yaml"),
          "G1": ("g1/third_party/menagerie/unitree_g1/fallcheck_g1.xml", "g1/third_party/policy.onnx", "g1/obs.yaml"),
          "Go1": ("playground_go1/third_party/scene/scene_mjx_feetonly_flat_terrain.xml",
                  "playground_go1/third_party/onnx/policy_fp32.onnx", "playground_go1/obs_walk.yaml")}


def scale(term, f):
    return lambda d: [t.update(scale=t.get("scale", 1.0) * f) for t in d["observation"] if t["term"] == term]


def swap(a, b):
    def change(d):
        o = d["observation"]
        i, j = ([t["term"] for t in o].index(x) for x in (a, b))
        o[i], o[j] = o[j], o[i]
    return change


def absolute(d):
    t = next(t for t in d["observation"] if t["term"] == "joint_pos")
    t["joints"] = {n: 0.0 for n in t.get("joints", d["action"]["joints"])}


def by_type(d):
    j = d["action"]["joints"]
    order = sorted(j, key=lambda n: (n.split("_", 1)[-1], n))
    d["action"]["joints"] = {n: j[n] for n in order}


# mistake: (what it does to the config, the terms it touches; None = no single term is at fault)
MISTAKES = {
    "nothing wrong": (lambda d: None, None),
    "gravity sign flipped": (scale("projected_gravity", -1), {"projected_gravity"}),
    "gravity and turning rate swapped": (swap("projected_gravity", "base_ang_vel"), {"projected_gravity", "base_ang_vel"}),
    "gravity and command swapped": (swap("projected_gravity", "command"), {"projected_gravity", "command"}),
    "joint angles not from the stance": (absolute, {"joint_pos"}),
    "turning rate x 5": (scale("base_ang_vel", 5), {"base_ang_vel"}),
    "joint speed x 20": (scale("joint_vel", 20), {"joint_vel"}),
    "turning rate x 0.2": (scale("base_ang_vel", 0.2), {"base_ang_vel"}),
    "joint speed x 0.05": (scale("joint_vel", 0.05), {"joint_vel"}),
    "turning rate sign flipped": (scale("base_ang_vel", -1), {"base_ang_vel"}),
    "joints in another order": (by_type, {"joint_pos", "joint_vel", "last_action"}),
    "action scale x 4": (lambda d: d["action"].update(scale=d["action"]["scale"] * 4), None),
}

for robot, paths in ROBOTS.items():
    model_path, policy_path, obs = (os.path.join(ROOT, p) for p in paths)
    model, policy, memory = mujoco.MjModel.from_xml_path(model_path), load_policy(policy_path), training_memory(policy_path)
    good = yaml.safe_load(open(obs))
    print(robot)
    for name, (change, touched) in MISTAKES.items():
        doc = copy.deepcopy(good)
        change(doc)
        env, cfg = _build(doc, copy.deepcopy(model))
        found = unlike_training(env, cfg, policy, CALM, memory)
        named = [f["term"] for f in found]
        verdict = "silent" if not named else "right" if touched and touched & set(named) else "WRONG"
        print(f"  {name:34s} {verdict:7s}", ", ".join(f"{f['term']} {f['distance']:.1f}{' at the start' if f['start'] else ''}" for f in found))
