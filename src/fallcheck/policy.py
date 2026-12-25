# Loads a policy (ONNX, TorchScript, or a Python function) behind one interface: policy(obs) -> action.
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .config import Config


class OnnxPolicy:
    def __init__(self, path: str):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # single thread: same numbers every time, and workers don't fight
        opts.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        except Exception as e:
            first = (str(e).strip().splitlines() or [type(e).__name__])[0]
            raise ValueError(f"{path} could not be loaded as an ONNX policy (empty, cut off or not ONNX?): {first}") from e
        inp, out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        self.name = inp.name
        self.in_dim = inp.shape[-1] if isinstance(inp.shape[-1], int) else None
        self.out_dim = out.shape[-1] if isinstance(out.shape[-1], int) else None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.name: obs[None, :].astype(np.float32)})[0][0]


class TorchPolicy:
    def __init__(self, path: str):
        try:
            import torch
        except ImportError as e:
            raise ImportError("TorchScript policies need PyTorch: pip install -e '.[torch]' from the fallcheck folder") from e
        if not hasattr(torch.jit, "load"):
            raise ImportError(f"This PyTorch ({torch.__version__}) has no torch.jit.load, so TorchScript files cannot be "
                              "loaded. Export the policy to ONNX instead (see examples/export_policy.py).")
        self.torch = torch
        torch.set_num_threads(1)
        try:
            self.model = torch.jit.load(path, map_location="cpu").eval()
        except Exception as e:
            raise ValueError(f"{path} is not a TorchScript file ({e}). Export with torch.jit.script/trace "
                             f"and torch.jit.save, or export to ONNX.") from e
        self.in_dim = self.out_dim = None      # not known without running it

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.from_numpy(obs[None, :].astype(np.float32))
            return self.model(x)[0].numpy()


class CallablePolicy:
    """`module:function`, for example `my_policies:stand`. The function takes a float32 vector, returns a vector."""
    def __init__(self, spec: str):
        module, _, func = spec.partition(":")
        sys.path.insert(0, os.getcwd())
        self.fn = getattr(importlib.import_module(module), func, None)
        if not callable(self.fn):
            raise ValueError(f"Python module '{module}' has no function called '{func}'.")
        self.in_dim = self.out_dim = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.asarray(self.fn(obs))


def is_code(spec: str) -> bool:
    """True for `module:function`: loading it runs Python, unlike a network file."""
    return ":" in spec and not os.path.exists(spec) and not spec.lower().endswith((".onnx", ".pt", ".pth"))


def load_policy(spec: str):
    if is_code(spec):
        return CallablePolicy(spec)
    if not os.path.exists(spec):
        raise FileNotFoundError(f"Policy file not found: {spec}")
    if spec.lower().endswith(".onnx"):
        return OnnxPolicy(spec)
    if spec.lower().endswith((".pt", ".pth")):
        return TorchPolicy(spec)
    raise ValueError(f"Don't know how to load '{spec}'. Use .onnx, .pt/.pth (TorchScript) or module:function.")


def check_policy_sizes(policy, cfg: Config):
    """Fail early, in plain words, when the policy and the observation/action layout disagree."""
    in_dim, out_dim = getattr(policy, "in_dim", None), getattr(policy, "out_dim", None)     # None: only known by running it
    if in_dim is not None and in_dim != cfg.obs_dim:
        hint = ""
        if max(cfg.history, default=1) == 1 and cfg.obs_dim and in_dim % cfg.obs_dim == 0:
            n = in_dim // cfg.obs_dim
            hint = f"\nThat is {n} times as many: the policy may take the last {n} steps of each term (history: {{steps: {n}}})."
        raise ValueError(
            f"Size mismatch: the policy expects {in_dim} inputs, but your observation layout builds "
            f"{cfg.obs_dim}:\n  {cfg.describe_obs()}\nCheck the observation list (terms, order, number of joints)." + hint)
    if out_dim is not None and out_dim != cfg.n_actions:
        raise ValueError(f"Size mismatch: the policy outputs {out_dim} values, but action.joints lists "
                         f"{cfg.n_actions} joints.")


def check_finite(action, when: str = ""):
    """A NaN or inf action is a broken policy (or export), not a fall of the robot: stop instead of counting it."""
    if not np.isfinite(np.asarray(action, dtype=np.float64)).all():
        raise ValueError(f"The policy returned NaN or inf{when}, so nothing was counted. Check the exported file "
                         "(normalisation statistics with a zero spread are a common cause) and the observation scales.")


def dry_run(env, policy, cfg: Config, conditions, sim_seed: int):
    """One call on a real observation: catches size problems for any policy kind, in plain words."""
    obs = env.reset(conditions, sim_seed)
    try:
        out = np.asarray(policy(obs))
    except Exception as e:
        raise ValueError(f"The policy failed on a {obs.shape[0]}-value observation ({cfg.describe_obs()}): {e}") from e
    if out.shape != (cfg.n_actions,):
        raise ValueError(f"The policy returned shape {out.shape}, expected ({cfg.n_actions},): one value per joint.")
    check_finite(out, " for the first observation")


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def external_files(path: str) -> list:
    """The files next to an .onnx that hold its weights (PyTorch's exporter writes `policy.onnx.data`), as the .onnx
    names them. Empty for other policies, and for a file that cannot be read (loading it then says why)."""
    if not path.lower().endswith(".onnx") or not os.path.isfile(path):
        return []
    try:
        import onnx
        model = onnx.load(path, load_external_data=False)
    except Exception:
        return []
    found = set()

    def tensor(t):
        if t.data_location == onnx.TensorProto.EXTERNAL:
            found.update(entry.value for entry in t.external_data if entry.key == "location")

    def graph(g):
        for t in g.initializer:
            tensor(t)
        for node in g.node:
            for a in node.attribute:
                tensor(a.t)
                for t in a.tensors:
                    tensor(t)
                graph(a.g)
                for sub in a.graphs:
                    graph(sub)

    graph(model.graph)
    for name in found:                     # these names are later joined to folders: they must stay inside them
        if os.path.isabs(name) or ".." in name.replace("\\", "/").split("/"):
            raise ValueError(f"{path} points to weights outside its own folder ({name}).")
    return sorted(found)


def policy_hash(path: str) -> str:
    """file_hash of the policy, including the weight files beside it. The same as file_hash when there are none."""
    extra = external_files(path)
    if not extra:
        return file_hash(path)
    h = hashlib.sha256()
    folder = os.path.dirname(os.path.abspath(path))
    for name in [None, *extra]:
        here = path if name is None else os.path.join(folder, name)
        h.update((name or "").encode() + b"\0")
        if os.path.isfile(here):
            h.update(file_hash(here).encode())
    return h.hexdigest()[:12]


def includes_hash(model: str) -> str | None:
    """A fingerprint of the files a model's XML <include>s, or None if it includes none. Meshes are not covered."""
    main = os.path.dirname(os.path.abspath(model))
    todo, seen = [os.path.abspath(model)], {}
    while todo:
        here = todo.pop()
        try:
            root = ET.parse(here).getroot()
        except (OSError, ET.ParseError):
            continue
        for node in root.iter("include"):
            name = node.get("file", "")
            for folder in (main, os.path.dirname(here)):       # MuJoCo resolves against the main model's folder
                path = os.path.normpath(os.path.join(folder, name))
                if name and os.path.isfile(path):
                    key = os.path.relpath(path, main).replace(os.sep, "/")
                    if key not in seen:
                        seen[key] = file_hash(path)
                        todo.append(path)
                    break
    if not seen:
        return None
    return hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest()[:12]
