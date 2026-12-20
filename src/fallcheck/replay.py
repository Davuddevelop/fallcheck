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

W, H = 640, 480            # replay frame size; the GIF is larger than before so the robot reads as a robot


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


def _font(size: int):
    """A scalable font that ships with Pillow, so the replay looks the same on every machine."""
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow older than 10.1: only the tiny bitmap font exists
        return ImageFont.load_default()


def _frame_grabber(env: Env, rec: dict, frames: list):
    """Returns a callback that draws a frame every third control step around the push.
    The camera looks at the robot from the side, so the push travels left to right across the picture."""
    import mujoco
    from PIL import Image, ImageDraw
    renderer = mujoco.Renderer(env.model, H, W)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False      # the mirror floor shows streaks on software renderers
    c = rec["conditions"]
    cam = mujoco.MjvCamera()
    cam.distance = max(0.9, 1.5 * float(env.model.stat.extent))       # scale to the robot, a Go1 is bigger than the example
    cam.azimuth = (c["push_yaw_deg"] + 90.0) % 360.0                # seen from the side: the push points to the right
    cam.elevation = -14
    t0, t1 = max(0.0, c["push_time"] - 0.35), c["push_time"] + 2.3
    big, mid, small = _font(22), _font(16), _font(13)
    chips = [("push", f"{c['push_impulse']:.1f} N*s requested"), ("slope", f"{c['slope_deg']:.1f} deg"),
             ("payload", f"{c['payload_kg']:.1f} kg"), ("friction", f"{c['friction']:.2f}"),
             ("motors", f"{c['motor_weakness_pct']:.0f}% weaker")]
    start = {"x": None}

    def grab(e: Env):
        t = e.k * e.dt
        if e.k % 3 or not (t0 <= t <= t1):
            return
        cam.lookat[:] = e.data.xpos[e.base] * np.array([1, 1, 0.55])
        renderer.update_scene(e.data, cam)
        img = Image.fromarray(renderer.render()).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        d.rectangle([0, 0, W, 50], fill=(11, 7, 20, 215))                          # top band: what was tested
        x = 12
        for label, value in chips:
            d.text((x, 6), label.upper(), font=small, fill=(154, 148, 180, 255))
            d.text((x, 23), value, font=mid, fill=(236, 234, 245, 255))
            x += int(max(d.textlength(label.upper(), font=small), d.textlength(value, font=mid))) + 22
        d.rectangle([0, H - 40, W, H], fill=(11, 7, 20, 215))                      # bottom band: time and result
        d.text((12, H - 31), f"run {rec['run']}", font=mid, fill=(154, 148, 180, 255))
        d.text((W // 2 - 30, H - 33), f"t = {t:4.2f} s", font=big, fill=(236, 234, 245, 255))
        down = e.is_down()
        if down:
            d.rectangle([W - 110, H - 34, W - 12, H - 8], fill=(255, 122, 20, 255))
            d.text((W - 96, H - 31), "FELL", font=mid, fill=(11, 7, 20, 255))
        # a push arrow at the moment of impact: tail on the robot, pointing to the right of the picture
        if abs(t - c["push_time"]) <= 0.1:
            cx, cy = W // 2, int(H * 0.5)
            d.line([cx - 250, cy - 10, cx - 140, cy - 10], fill=(255, 122, 20, 255), width=6)
            d.polygon([(cx - 140, cy - 28), (cx - 104, cy - 10), (cx - 140, cy + 8)], fill=(255, 122, 20, 255))
        # a thin timeline under the picture with the push marked
        span = t1 - t0
        d.rectangle([0, H - 42, W, H - 40], fill=(42, 35, 66, 255))
        d.rectangle([0, H - 42, int(W * (t - t0) / span), H - 40], fill=(255, 122, 20, 255) if down else (47, 134, 255, 255))
        d.rectangle([int(W * (c["push_time"] - t0) / span) - 1, H - 48, int(W * (c["push_time"] - t0) / span) + 1, H - 40], fill=(236, 234, 245, 255))
        frames.append(np.asarray(Image.alpha_composite(img, over).convert("RGB")))
    return grab


def save_gif(frames: list, path: str):
    import imageio.v2 as imageio
    # about 17 frames per second, real time (a third of the 50 Hz control steps); the last frame holds so the result can be read
    imageio.mimsave(path, frames, duration=[0.06] * (len(frames) - 1) + [1.5], loop=0)
