# Re-runs a single case from runs.jsonl exactly, and (optionally) renders it to a GIF.
from __future__ import annotations

import math
import os

import numpy as np

from .config import load_config
from .policy import file_hash, load_policy
from .runner import read_runs
from .sampling import Conditions
from .sim import Env, run_episode

W, H = 400, 300


def replay_case(runs_path: str, run: int, model=None, policy=None, obs=None, gif: str | None = None):
    """Returns (new_result, same). `same` is True when every stored number matches exactly."""
    meta, rows = read_runs(runs_path)
    rec = next((r for r in rows if r["run"] == run), None)
    if rec is None:
        raise ValueError(f"run {run} not found (file has runs 0..{len(rows) - 1}).")
    model, policy, obs = model or meta["model"], policy or meta["policy"], obs or meta["obs"]
    for label, path, want in (("model", model, meta["model_hash"]), ("policy", policy, meta["policy_hash"])):
        if want and os.path.exists(path) and file_hash(path) != want:
            print(f"warning: the {label} file differs from the one used in the run (hash changed).")
    cfg = load_config(obs)
    if cfg.hash != meta["config_hash"]:
        print("warning: the observation/box config differs from the one used in the run (hash changed).")
    env, pol = Env(model, cfg), load_policy(policy)
    c = Conditions(**rec["conditions"])
    frames = []
    on_step = _frame_grabber(env, rec, frames) if gif else None
    res = run_episode(env, pol, c, rec["seeds"]["sim"], rec["seeds"]["policy"], on_step=on_step)
    same = all(getattr(res, k) == rec[k] for k in
               ("fell", "fall_time", "max_tilt_deg", "delivered_impulse", "final_hash"))
    if gif:
        save_gif(frames, gif)
    return res, same


def _frame_grabber(env: Env, rec: dict, frames: list):
    """Returns a callback that draws a frame every other control step around the push."""
    import mujoco
    from PIL import Image, ImageDraw
    renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.9, 135, -18
    c = rec["conditions"]
    t0, t1 = max(0.0, c["push_time"] - 0.4), c["push_time"] + 2.5
    lines = [f"run {rec['run']}   slope {c['slope_deg']:.1f} deg   payload {c['payload_kg']:.2f} kg",
             f"friction {c['friction']:.2f}   motors -{c['motor_weakness_pct']:.1f}%   push yaw {c['push_yaw_deg']:.0f} deg",
             f"push: requested {c['push_impulse']:.2f} N*s, delivered {rec['delivered_impulse']:.2f} N*s"]

    def grab(e: Env):
        t = e.k * e.dt
        if e.k % 2 or not (t0 <= t <= t1):
            return
        cam.lookat[:] = e.data.xpos[e.base]
        renderer.update_scene(e.data, cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, W, 38], fill=(0, 0, 0))
        for i, text in enumerate(lines):
            draw.text((6, 2 + 12 * i), text, fill=(255, 255, 255))
        draw.text((W - 90, H - 14), f"t = {t:4.2f} s", fill=(0, 0, 0))
        if e.is_down():
            draw.text((6, H - 14), "DOWN", fill=(200, 0, 0))
        frames.append(np.asarray(img))
    return grab


def save_gif(frames: list, path: str):
    import imageio.v2 as imageio
    imageio.mimsave(path, frames, duration=0.04, loop=0)       # 25 frames per second
