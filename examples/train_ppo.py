# A small PPO trainer (plain PyTorch) that teaches the example quadruped to stand and resist pushes,
# then exports the policy as ONNX for `fallcheck run`. Meant to be READ: every step is commented.
#
#   python examples/train_ppo.py --minutes 10          (needs: pip install "fallcheck[torch]" onnx)
#
# PPO in one paragraph: run the current policy in many simulated robots and record what happened
# (observation, action, reward). Work out, for every step, how much better the action turned out than
# the critic expected (the "advantage"). Nudge the policy to make good actions more likely, but never
# change it by more than a small factor (the "clip") so one bad update cannot wreck it.
import argparse
import dataclasses
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from fallcheck.config import load_config                     # noqa: E402
from fallcheck.sampling import derive_seed, sample_conditions  # noqa: E402
from fallcheck.sim import Env                                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore", category=DeprecationWarning)   # torch.onnx's old-exporter notice

# By default (--box default) we train in the same box fallcheck tests in. `--box train` trains in this
# GENTLER box instead (smaller pushes, slopes, ...), which shows the usual failure: fine where it trained,
# falls outside it.
TRAIN_BOX = {"push_impulse": (0.0, 3.0), "push_yaw_deg": (0.0, 360.0), "push_time": (0.5, 1.5),
             "slope_deg": (0.0, 5.0), "payload_kg": (0.0, 1.0), "friction": (0.6, 1.0),
             "motor_weakness_pct": (0.0, 10.0)}


def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_out))


def reward(env, action, prev_action, pose_weight):
    """What we want: stay upright and at height, stay near the default stance, move smoothly."""
    tilt = np.radians(env.tilt_deg())
    r = 1.0                                                  # a little for every step we are still standing
    r -= 4.0 * tilt ** 2                                     # lean penalty
    r -= pose_weight * np.mean((env.data.qpos[env.qadr] - env.default) ** 2)   # stay near the default pose
    r -= 0.05 * np.mean((action - prev_action) ** 2)         # smooth actions
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "quadruped.xml"))
    ap.add_argument("--obs", default=os.path.join(HERE, "obs.yaml"))
    ap.add_argument("--out", default=os.path.join(HERE, "policy.onnx"))
    ap.add_argument("--minutes", type=float, default=10.0, help="training time budget")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1, help="results depend a lot on the seed, see README")
    ap.add_argument("--box", choices=["train", "default"], default="default",
                    help="train = the gentler TRAIN_BOX above; default = the same box fallcheck tests in")
    ap.add_argument("--pose-weight", type=float, default=0.5, help="penalty for leaving the default stance")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cfg = load_config(args.obs)
    if args.box == "train":
        cfg = dataclasses.replace(cfg, box=TRAIN_BOX)    # otherwise: train in the box given by the YAML
    envs = [Env(args.model, cfg) for _ in range(args.envs)]
    obs_dim, act_dim = cfg.obs_dim, cfg.n_actions

    actor = mlp(obs_dim, act_dim)                            # obs -> mean action (this is what we export)
    critic = mlp(obs_dim, 1)                                 # obs -> "how much reward do I expect from here?"
    log_std = nn.Parameter(torch.full((act_dim,), -1.0))     # exploration noise, learned
    with torch.no_grad():
        actor[-1].weight.mul_(0.01)                          # start by doing ~nothing (the default stance is stable)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters(), log_std], lr=3e-4)

    T, GAMMA, LAM, CLIP, EPOCHS, MINIBATCH = 64, 0.99, 0.95, 0.2, 4, 512
    episode = [0] * args.envs                                # per-env episode counter, for fresh seeds

    def reset(i):
        k = episode[i]; episode[i] += 1
        c = sample_conditions(cfg, derive_seed(args.seed, 100 + i, k))
        return envs[i].reset(c, derive_seed(args.seed, 200 + i, k))

    obs = np.stack([reset(i) for i in range(args.envs)])
    prev_a = np.zeros((args.envs, act_dim))
    ep_ret, finished_ret, finished_falls = np.zeros(args.envs), [], []
    t_start, it, total_steps = time.time(), 0, 0

    while time.time() - t_start < args.minutes * 60:
        # ---------- 1. collect experience ----------
        B = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val")}
        for _ in range(T):
            o = torch.as_tensor(obs.copy())                  # copy: `obs` is overwritten in place below
            with torch.no_grad():
                dist = torch.distributions.Normal(actor(o), log_std.exp())
                a = dist.sample()
                B["logp"].append(dist.log_prob(a).sum(-1)); B["val"].append(critic(o).squeeze(-1))
            a_np = a.numpy().astype(np.float64)
            rew, done = np.zeros(args.envs), np.zeros(args.envs)
            for i, env in enumerate(envs):
                nxt = env.step(a_np[i])
                rew[i] = reward(env, a_np[i], prev_a[i], args.pose_weight)
                fell = env.is_down()
                if fell:
                    rew[i] -= 5.0                            # falling is bad
                ep_ret[i] += rew[i]
                if fell or env.k >= env.n_steps:             # fell, or the episode ran out: start a new one
                    done[i] = 1.0                            # (time-outs are treated as ends: a small simplification)
                    finished_ret.append(ep_ret[i]); finished_falls.append(float(fell)); ep_ret[i] = 0.0
                    nxt = reset(i); a_np[i] = 0.0
                prev_a[i] = a_np[i]
                obs[i] = nxt
            B["obs"].append(o); B["act"].append(a)
            B["rew"].append(torch.as_tensor(rew, dtype=torch.float32)); B["done"].append(torch.as_tensor(done, dtype=torch.float32))
            total_steps += args.envs

        # ---------- 2. advantages (GAE): "how much better than expected was this step?" ----------
        with torch.no_grad():
            last_val = critic(torch.as_tensor(obs)).squeeze(-1)
        adv, running = torch.zeros(T, args.envs), torch.zeros(args.envs)
        for t in reversed(range(T)):
            next_val = last_val if t == T - 1 else B["val"][t + 1]
            not_done = 1.0 - B["done"][t]
            delta = B["rew"][t] + GAMMA * next_val * not_done - B["val"][t]
            running = delta + GAMMA * LAM * not_done * running
            adv[t] = running
        val = torch.stack(B["val"]); returns = adv + val
        flat = lambda x: x.reshape(T * args.envs, *x.shape[2:])
        f_obs, f_act, f_logp = flat(torch.stack(B["obs"])), flat(torch.stack(B["act"])), flat(torch.stack(B["logp"]))
        f_adv, f_ret = flat(adv), flat(returns)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        # ---------- 3. update the networks ----------
        for _ in range(EPOCHS):
            for idx in torch.randperm(T * args.envs).split(MINIBATCH):
                dist = torch.distributions.Normal(actor(f_obs[idx]), log_std.exp())
                ratio = (dist.log_prob(f_act[idx]).sum(-1) - f_logp[idx]).exp()   # new prob / old prob
                policy_loss = -torch.min(ratio * f_adv[idx], ratio.clamp(1 - CLIP, 1 + CLIP) * f_adv[idx]).mean()
                value_loss = ((critic(f_obs[idx]).squeeze(-1) - f_ret[idx]) ** 2).mean()
                opt.zero_grad(); (policy_loss + 0.5 * value_loss).backward()
                nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters(), log_std], 1.0)
                opt.step()

        it += 1
        if it % 25 == 0 and finished_ret:
            n = min(len(finished_ret), 100)
            print(f"iter {it:4d}  steps {total_steps:8d}  minutes {(time.time() - t_start) / 60:4.1f}  "
                  f"mean return {np.mean(finished_ret[-n:]):7.1f}  falls in training {100 * np.mean(finished_falls[-n:]):4.1f}%", flush=True)

    # ---------- export: just the actor, as ONNX ----------
    actor.eval()
    torch.onnx.export(actor, torch.zeros(1, obs_dim), args.out, input_names=["obs"], output_names=["action"],
                      opset_version=17, dynamo=False)
    print(f"saved {args.out}  ({total_steps} environment steps)")


if __name__ == "__main__":
    main()
