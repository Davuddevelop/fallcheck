# Does each condition actually change the simulation?
#
# A setting can silently do nothing (floor friction once did nothing on models that list contacts as <pair>).
# A result that says "falls did not depend on friction" is then not a finding, it is a test that never ran.
# So before a campaign, each condition is set to two different values, everything else the same, and the two
# simulations are compared. If they are identical to the last bit, the condition had no effect.
#
# This shows that a condition changes the simulation, not that it changes it realistically.
from __future__ import annotations

import numpy as np

from .config import CONDITIONS, Config
from .sampling import Conditions

PUSH_SHAPE = ("push_yaw_deg", "push_time")          # these only mean something if there is a push


def _trace(env, policy, conditions: dict, seed: int, until_s: float) -> np.ndarray | None:
    """The states of a short run, or None if the simulation blew up: then nothing can be told from them."""
    obs = env.reset(Conditions(**conditions), seed)
    out = []
    for _ in range(min(env.n_steps, int(round(until_s / env.dt)))):
        obs = env.step(policy(obs))
        if env.blew_up():
            return None
        out.append(np.concatenate([env.data.qpos, env.data.qvel]))
    return np.array(out)


def _pair(name: str, box: dict):
    """The two values to compare, or None if the report claims nothing about this condition."""
    low, high = box[name]
    if high > low:
        return low, high
    if name in PUSH_SHAPE or (name != "friction" and low == 0):
        return None                                  # held at "none": nothing is claimed
    return (low, low * 0.5) if name == "friction" else (low, 0.0)


def condition_effects(env, policy, cfg: Config, seed: int = 0) -> dict:
    """{condition: True if it changed the simulation, False if it did not}. Conditions that claim nothing are left out."""
    box = cfg.box
    base = {n: (box[n][0] + box[n][1]) / 2 for n in CONDITIONS}
    base["push_time"] = box["push_time"][0]
    found = {}
    for name in CONDITIONS:
        values = _pair(name, box)
        if values is None:
            continue
        here = dict(base)
        if name in PUSH_SHAPE:
            if box["push_impulse"][1] == 0:
                continue
            here["push_impulse"] = box["push_impulse"][1]
        last_push = max(values) if name == "push_time" else here["push_time"]
        a, b = (_trace(env, policy, {**here, name: v}, seed, last_push + 1.0) for v in values)
        if a is None or b is None:                     # blown up: the runs will say so; "no effect" would be a wrong cause
            continue
        found[name] = not (a.shape == b.shape and np.array_equal(a, b, equal_nan=True))
    return found
