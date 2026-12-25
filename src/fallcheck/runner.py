# Runs N episodes (in parallel), writes runs.jsonl, and exposes the small Python API: check().
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import sys
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np
import onnxruntime

from . import __version__
from .effects import condition_effects
from .config import Config, load_config
from .policy import check_policy_sizes, dry_run, file_hash, includes_hash, load_policy, policy_hash
from .sampling import STREAM_POLICY, STREAM_SAMPLING, STREAM_SIM, Conditions, derive_seed, sample_conditions
from .sim import Env, run_episode
from .stats import wilson_interval

_worker = {}   # each worker process keeps its own env and policy here


def _init_worker(model_path, obs_path, policy_spec):
    cfg = load_config(obs_path)
    _worker["env"] = Env(model_path, cfg)
    _worker["policy"] = load_policy(policy_spec)


def _one_run(task: dict) -> dict:
    from .sampling import Conditions
    c = Conditions(**task["conditions"])
    r = run_episode(_worker["env"], _worker["policy"], c, task["seeds"]["sim"], task["seeds"]["policy"])
    return {"type": "run", "run": task["run"], "conditions": task["conditions"], "seeds": task["seeds"], **asdict(r)}


def make_tasks(cfg: Config, runs: int, base_seeds: dict) -> list:
    tasks = []
    for i in range(runs):
        seeds = {"sampling": derive_seed(base_seeds["sampling"], STREAM_SAMPLING, i),
                 "sim": derive_seed(base_seeds["sim"], STREAM_SIM, i),
                 "policy": derive_seed(base_seeds["policy"], STREAM_POLICY, i)}
        tasks.append({"run": i, "seeds": seeds, "conditions": sample_conditions(cfg, seeds["sampling"]).to_dict()})
    return tasks


def environment_info() -> dict:
    return {"fallcheck": __version__, "mujoco": mujoco.__version__, "python": platform.python_version(),
            "numpy": np.__version__, "onnxruntime": onnxruntime.__version__, "platform": platform.platform()}


@dataclass
class Result:
    meta: dict
    runs: list
    out_dir: str | None = None
    files: list = field(default_factory=list)   # paths of the files check() really wrote

    @property
    def n(self): return len(self.runs)
    @property
    def falls(self): return sum(r["fell"] for r in self.runs)
    @property
    def rate(self): return self.falls / self.n
    @property
    def interval(self): return wilson_interval(self.falls, self.n)


def check(model: str, policy: str, obs: str, runs: int = 300, out_dir: str | None = "fallcheck_out",
          seed_sampling: int = 0, seed_sim: int = 0, seed_policy: int = 0,
          workers: int | None = None, render: bool = True, progress: bool = True) -> Result:
    """Run `runs` episodes of `policy` on `model` under the test box in `obs`. Returns a Result."""
    if runs < 1:
        raise ValueError(f"--runs must be at least 1, got {runs}.")
    if not os.path.exists(model):
        raise FileNotFoundError(f"Model file not found: {model}")
    if out_dir:                                             # before the runs, not after them
        there = os.path.abspath(out_dir)
        while not os.path.exists(there) and os.path.dirname(there) != there:
            there = os.path.dirname(there)
        if not os.path.isdir(there):
            raise ValueError(f"--out {out_dir}: {there} is a file, so no folder can be made there. Choose another --out.")
    cfg = load_config(obs)
    env = Env(model, cfg)                                   # fails early on a bad model / joint names
    pol = load_policy(policy)
    check_policy_sizes(pol, cfg)
    tasks = make_tasks(cfg, runs, {"sampling": seed_sampling, "sim": seed_sim, "policy": seed_policy})
    dry_run(env, pol, cfg, Conditions(**tasks[0]["conditions"]), tasks[0]["seeds"]["sim"])   # size problems, for any policy kind
    effects = condition_effects(env, pol, cfg, tasks[0]["seeds"]["sim"])
    dead = [n for n, changed in effects.items() if not changed]
    if dead:
        print(f"warning: {', '.join(dead)} had NO EFFECT on the simulation: the runs do not test it. "
              "Check the model and your YAML.", file=sys.stderr)

    workers = workers or min(os.cpu_count() or 1, runs)
    results = []
    if workers == 1:
        _init_worker(model, obs, policy)
        for k, t in enumerate(tasks):
            results.append(_one_run(t)); _progress(progress, k + 1, runs, results)
    else:
        # "spawn" starts clean worker processes on every OS (safer with onnxruntime than fork).
        with mp.get_context("spawn").Pool(workers, _init_worker, (model, obs, policy)) as pool:
            for k, res in enumerate(pool.imap(_one_run, tasks, chunksize=2)):
                results.append(res); _progress(progress, k + 1, runs, results)
    if progress and sys.stderr.isatty():
        print(file=sys.stderr)

    meta = {"type": "meta", "record_format": 1, **environment_info(), "config_hash": cfg.hash, "config": cfg.resolved,
            "model": os.path.abspath(model), "model_hash": file_hash(model),
            "policy": os.path.abspath(policy) if os.path.exists(policy) else policy,
            "policy_hash": policy_hash(policy) if os.path.exists(policy) else None,
            "obs": os.path.abspath(obs), "runs": runs,
            "base_seeds": {"sampling": seed_sampling, "sim": seed_sim, "policy": seed_policy},
            "condition_effects": effects}
    included = includes_hash(model)
    if included:                                           # a new key: model_hash stays the top file, as in older records
        meta["model_includes_hash"] = included
    result = Result(meta, results, out_dir)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        write_runs(os.path.join(out_dir, "runs.jsonl"), meta, results)
        from .report import write_reports
        result.files = [os.path.join(out_dir, "runs.jsonl")] + write_reports(out_dir, result, render=render)
    return result


def _progress(show, done, total, results):
    """On a terminal: one line that updates. In a log or pipe: a plain line every 10%, so the file stays readable."""
    if not show:
        return
    falls = sum(r["fell"] for r in results)
    msg = f"  {done}/{total} runs ({100 * done // total}%)  falls so far: {falls}"
    if sys.stderr.isatty():
        if done % 5 == 0 or done == total:
            print("\r" + msg, end="", file=sys.stderr, flush=True)
    else:
        step = max(1, total // 10)
        if done % step == 0 or done == total:
            print(msg, file=sys.stderr, flush=True)


def write_runs(path: str, meta: dict, runs: list):
    with open(path, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for r in sorted(runs, key=lambda r: r["run"]):
            f.write(json.dumps(r) + "\n")


def read_runs(path: str):
    with open(path) as f:
        try:
            rows = [json.loads(line) for line in f if line.strip()]
        except ValueError as e:                              # not JSON, or not text at all
            raise ValueError(f"{path} is not a fallcheck runs file (it is not one JSON record per line).") from e
    if not rows or rows[0].get("type") != "meta":
        raise ValueError(f"{path} is not a fallcheck runs file (first line should be the 'meta' record).")
    return rows[0], rows[1:]
