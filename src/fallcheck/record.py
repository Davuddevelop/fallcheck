# Checks a runs.jsonl against the record format (docs/record-format.md), and makes a copy that is safe to share.
# No simulation is needed: the conditions are re-drawn from the seeds and compared, which shows the runs were
# sampled uniformly from the declared box.
from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace

from .config import CONDITIONS
from .sampling import STREAM_POLICY, STREAM_SAMPLING, STREAM_SIM, derive_seed, sample_conditions

RECORD_FORMAT = 1
META_KEYS = ("fallcheck", "mujoco", "python", "numpy", "onnxruntime", "config_hash", "config", "model_hash",
             "policy_hash", "obs", "runs", "base_seeds")
RUN_KEYS = ("run", "conditions", "seeds", "fell", "fall_time", "max_tilt_deg", "requested_impulse",
            "delivered_impulse", "steps", "final_hash")


def _is_absolute(p: str) -> bool:
    """A path from any operating system: a record made on Linux may be checked on Windows and the reverse."""
    return PurePosixPath(p).is_absolute() or PureWindowsPath(p).is_absolute() or p.startswith(("/", "\\"))


def _base_name(p: str) -> str:
    return re.split(r"[\\/]", p)[-1]


def _read(path: str):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows or rows[0].get("type") != "meta":
        raise ValueError(f"{path} is not a fallcheck runs file (first line should be the 'meta' record).")
    return rows[0], rows[1:]


def validate(path: str):
    """Returns (problems, warnings). A record with problems must not be shared or published."""
    meta, runs = _read(path)
    bad, warn = [], []
    for k in META_KEYS:
        if meta.get(k) is None:
            bad.append(f"meta is missing '{k}'")
    if bad:
        return bad, warn
    if meta.get("record_format", 1) != RECORD_FORMAT:
        bad.append(f"record_format {meta.get('record_format')} is not understood (this tool reads {RECORD_FORMAT})")
    if meta["runs"] != len(runs):
        bad.append(f"meta says {meta['runs']} runs but the file has {len(runs)}")
    if sorted(r.get("run", -1) for r in runs) != list(range(len(runs))):
        bad.append("run numbers are not 0..N-1 without gaps or repeats")
    box = meta["config"]["box"]
    if set(box) != set(CONDITIONS):
        bad.append("the box does not list exactly the conditions this tool samples")
        return bad, warn
    cfg = SimpleNamespace(box=box)
    base = meta["base_seeds"]
    wrong = 0
    for r in runs:
        missing = [k for k in RUN_KEYS if k not in r]
        if missing:
            bad.append(f"run {r.get('run')} is missing {missing}")
            continue
        i = r["run"]
        want = {"sampling": derive_seed(base["sampling"], STREAM_SAMPLING, i),
                "sim": derive_seed(base["sim"], STREAM_SIM, i),
                "policy": derive_seed(base["policy"], STREAM_POLICY, i)}
        if r["seeds"] != want or sample_conditions(cfg, want["sampling"]).to_dict() != r["conditions"]:
            wrong += 1
    if wrong:
        bad.append(f"{wrong} run(s) do not match uniform sampling from the declared box and seeds "
                   "(edited file, or directed search): their rates must not be quoted")
    for k in ("model", "policy", "obs"):
        if isinstance(meta.get(k), str) and _is_absolute(meta[k]):
            warn.append(f"meta.{k} is an absolute path on your machine; use --share to remove it")
    return bad, warn


def share_copy(path: str, out: str) -> str:
    """Writes a copy with local paths reduced to file names and the record format stamped. Nothing else changes."""
    if Path(out).exists():
        raise ValueError(f"{out} already exists; choose another name so nothing is overwritten.")
    meta, runs = _read(path)
    for k in ("model", "policy", "obs"):
        if isinstance(meta.get(k), str):
            meta[k] = _base_name(meta[k])
    meta["record_format"] = RECORD_FORMAT
    with open(out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for r in runs:
            f.write(json.dumps(r) + "\n")
    return out
