# Re-runs a single case from runs.jsonl exactly, and (optionally) renders it to a GIF.
from __future__ import annotations

import math
import os

import numpy as np

from .config import load_config
from .policy import file_hash, includes_hash, is_code, load_policy, policy_hash
from .runner import read_runs
from .sampling import Conditions
from .sim import Env, run_episode

W, H = 720, 450            # replay frame size; drawn at twice this and scaled down so edges stay smooth
SS = 2


def replay_case(runs_path: str, run: int, model=None, policy=None, obs=None, gif: str | None = None):
    """Returns (new_result, same). `same` is True when every stored number matches exactly."""
    meta, rows = read_runs(runs_path)
    rec = next((r for r in rows if r["run"] == run), None)
    if rec is None:
        raise ValueError(f"run {run} not found (file has runs 0..{len(rows) - 1}).")
    if not policy and is_code(str(meta["policy"])):
        # a runs file can come from someone else, and this name would import and run a module of their choosing
        raise ValueError(f"this run used the Python policy {meta['policy']!r}, and replaying it runs that code. If you trust "
                         f"it, say so by naming it: --policy {meta['policy']}")
    model, policy, obs = model or meta["model"], policy or meta["policy"], obs or meta["obs"]
    for label, path, want in (("model", model, meta["model_hash"]), ("policy", policy, meta["policy_hash"])):
        # records made before weight files were hashed hold the hash of the .onnx alone
        now = (lambda: (file_hash(path),)) if label == "model" else (lambda: (file_hash(path), policy_hash(path)))
        if want and os.path.exists(path) and want not in now():
            print(f"warning: the {label} file differs from the one used in the run (hash changed).")
    if meta.get("model_includes_hash") and os.path.exists(model) and includes_hash(model) != meta["model_includes_hash"]:
        print("warning: a file the model includes differs from the one used in the run (hash changed).")
    cfg = load_config(obs)
    if cfg.hash != meta["config_hash"]:
        print("warning: the observation/box config differs from the one used in the run (hash changed).")
    elif "config" in meta:
        for (where, then), (_, now) in zip(_joint_orders(meta["config"]), _joint_orders(cfg.resolved)):
            if then != now:
                print(f"warning: joint order differs: {where} in {obs} is not in the order the run used ({', '.join(then)}).")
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


def _joint_orders(config: dict) -> list:
    """(where, joint names in their order) for every place the order matters. The fingerprint ignores the order."""
    return ([("action.joints", list(config["action"]["joints"]))] +
            [(f"the joints of {t['term']}", list(t["joints"])) for t in config["observation"] if "joints" in t])


def _font(size: int):
    """A scalable font that ships with Pillow, so the replay looks the same on every machine."""
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                       # Pillow older than 10.1: only the tiny bitmap font exists
        return ImageFont.load_default()


def _studio(model):
    """A plain light studio, so a dark robot reads clearly. Changes how things look only, never the physics."""
    import mujoco
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            model.geom_matid[g] = -1
            model.geom_rgba[g] = (0.98, 0.98, 1.0, 1.0)
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.35
    model.vis.headlight.specular[:] = 0.15
    if model.nlight:
        model.light_castshadow[1:] = False             # one shadow, not one per light
        model.light_diffuse[1:] = 0.0
        model.light_diffuse[0] = 0.35
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), W * SS)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), H * SS)


def _floor_grid(scene, data, floor, centre, step):
    """Thin lines lying on the floor (tilted with it), so sliding and slopes can be seen."""
    import mujoco
    if floor is None:
        return
    origin, mat = data.geom_xpos[floor], data.geom_xmat[floor].reshape(3, 3)
    local = mat.T @ (centre - origin)
    snap = np.round(local[:2] / step) * step
    n = 16
    for axis in (0, 1):
        for i in range(-n, n + 1):
            if scene.ngeom >= scene.maxgeom:
                return
            pos = np.array([snap[0], snap[1], 0.001])
            pos[axis] += i * step
            size = np.array([step * 0.012, step * n, 0.0005])
            if axis == 1:
                size[0], size[1] = size[1], size[0]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, size, origin + mat @ pos,
                                mat.flatten(), np.array([0.72, 0.72, 0.78, 1.0], dtype=np.float32))
            scene.ngeom += 1


def _frame_grabber(env: Env, rec: dict, frames: list):
    """Returns a callback that draws every control step around the push; played back at half speed.
    The camera looks at the robot from the side, so the push travels left to right across the picture."""
    import mujoco
    from PIL import Image, ImageDraw
    _studio(env.model)
    renderer = mujoco.Renderer(env.model, H * SS, W * SS)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False      # the mirror floor shows streaks on software renderers
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = False          # the background is painted below
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = False
    floor = next((g for g in range(env.model.ngeom) if env.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE), None)
    c = rec["conditions"]
    cam = mujoco.MjvCamera()
    size = {"r": None}                                                     # robot radius, measured on the first frame
    cam.azimuth = (c["push_yaw_deg"] + 90.0) % 360.0                      # seen from the side: the push points right
    cam.elevation = -16
    start, t1 = c["push_time"], c["push_time"] + 1.4
    if rec.get("fall_time") is not None and rec["fall_time"] - 0.7 < start:   # fell before the push: show the fall itself
        start, t1 = rec["fall_time"] - 0.7, rec["fall_time"] + 1.0
    t0 = max(0.0, start - 0.3)
    fade = np.linspace(0, 1, H * SS)[:, None, None]
    sky = ((1 - fade) * np.array([236, 237, 242]) + fade * np.array([212, 213, 221])).astype(np.uint8)
    ink, soft, orange, white = (23, 18, 42, 255), (100, 95, 122, 255), (232, 96, 10, 255), (255, 255, 255, 255)
    big, mid, small = _font(20 * SS), _font(15 * SS), _font(11 * SS)
    chips = [("push (requested)", f"{c['push_impulse']:.1f} N*s"), ("slope", f"{c['slope_deg']:.1f} deg"),
             ("payload", f"{c['payload_kg']:.1f} kg"), ("friction", f"{c['friction']:.2f}"),
             ("motors", f"{c['motor_weakness_pct']:.0f}% weaker")]
    look = {"p": None}

    def grab(e: Env):
        t = e.k * e.dt
        if not (t0 <= t <= t1):
            return
        if size["r"] is None:                                              # scale to the robot, not to the floor
            body = e.model.geom_bodyid > 0
            far = np.linalg.norm(e.data.geom_xpos[body] - e.data.xpos[e.base], axis=1) + e.model.geom_rbound[body]
            size["r"] = float(far.max())
            above = float(e.data.geom_xpos[body][:, 2].max() - e.data.xpos[e.base][2])
            size["tall"] = above > 0.35 * size["r"]                        # a humanoid: keep its head below the numbers
            cam.distance = (2.9 if size["tall"] else 2.5) * size["r"]
        target = e.data.xpos[e.base] * np.array([1, 1, 1.0 if size["tall"] else 0.6])
        look["p"] = target if look["p"] is None else look["p"] + 0.12 * (target - look["p"])   # the camera follows gently
        cam.lookat[:] = look["p"]
        renderer.update_scene(e.data, cam)
        _floor_grid(renderer.scene, e.data, floor, look["p"], max(0.1, round(size["r"] / 2, 1)))
        pix = renderer.render()
        pix = np.where((pix.sum(axis=2) == 0)[:, :, None], sky, pix).astype(np.uint8)
        img = Image.fromarray(pix).convert("RGBA")
        d = ImageDraw.Draw(img)
        s = SS
        x = 20 * s
        for label, value in chips:                                        # what was tested
            d.text((x, 16 * s), label.upper(), font=small, fill=soft)
            d.text((x, 31 * s), value, font=mid, fill=ink)
            x += int(max(d.textlength(label.upper(), font=small), d.textlength(value, font=mid))) + 28 * s
        down = e.is_down()
        if abs(t - c["push_time"]) <= 0.12:                               # the push, at the moment it lands
            cx, cy = W * s // 2, int(H * s * 0.52)
            d.line([cx - 290 * s, cy, cx - 205 * s, cy], fill=orange, width=10 * s)
            d.polygon([(cx - 208 * s, cy - 20 * s), (cx - 170 * s, cy), (cx - 208 * s, cy + 20 * s)], fill=orange)
        d.text((20 * s, H * s - 34 * s), f"run {rec['run']}  |  t = {t:4.2f} s  |  half speed, simulation", font=mid, fill=soft)
        if down:
            d.rounded_rectangle([W * s - 108 * s, H * s - 46 * s, W * s - 20 * s, H * s - 12 * s], radius=6 * s, fill=orange)
            d.text((W * s - 88 * s, H * s - 41 * s), "FELL", font=big, fill=white)
        frac = (t - t0) / (t1 - t0)
        d.rectangle([0, H * s - 4 * s, int(W * s * frac), H * s], fill=orange if down else ink)
        frames.append(np.asarray(img.convert("RGB").resize((W, H), Image.LANCZOS)))
    return grab


def save_gif(frames: list, path: str):
    import imageio.v2 as imageio
    if not frames:
        raise ValueError("no frames to draw: the run ended before the part of it the replay shows")
    # every 50 Hz control step shown for 40 ms is half speed; the last frame holds so the result can be read
    imageio.mimsave(path, frames, duration=[0.04] * (len(frames) - 1) + [1.6], loop=0)
