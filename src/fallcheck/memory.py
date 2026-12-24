# What a policy remembers from training. Many policies carry the average and spread of every input they were trained on,
# to normalise it. That is a free record of training: if an input here is far outside it, the input is probably built
# differently from training, and we can say WHICH one without a recording from the training simulator.
from __future__ import annotations

import numpy as np

FAR = 4.0                 # typical distance from the training average, in training spreads, that we call "unlike training"
FAR_MOVING = 6.0          # the same once the robot moves: a stumble alone already takes inputs some way out
MOVING_S = 0.2            # how long we look once it moves
FLAT = 1e-3               # an input whose training spread is below this did not move in training


def _pair(mean, std, n=None):
    mean, std = np.asarray(mean, dtype=float).ravel(), np.asarray(std, dtype=float).ravel()
    if mean.size < 2 or mean.size != std.size or (n and mean.size != n) or not (std >= 0).all() or not np.isfinite(mean).all():
        return None
    return mean, std


def _from_onnx(path: str):
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as e:
        raise ImportError("Reading the averages stored in an .onnx file needs the onnx package: pip install onnx") from e
    graph = onnx.load(path).graph
    known = {i.name: i for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            known.update({node.output[0]: a.t for a in node.attribute if a.name == "value"})
    same = {graph.input[0].name}                             # the input, also under the names plain copies give it
    centred: dict = {}
    for node in graph.node:
        a = list(node.input)
        if node.op_type in ("Identity", "Cast", "Flatten", "Reshape") and a[0] in same:
            same.add(node.output[0])
        elif node.op_type == "Sub" and a[0] in same and a[1] in known:
            centred[node.output[0]] = numpy_helper.to_array(known[a[1]])
        elif node.op_type in ("Div", "Mul") and a[0] in centred and a[1] in known:
            k = numpy_helper.to_array(known[a[1]]).astype(float)
            with np.errstate(divide="ignore"):
                return _pair(centred[a[0]], k if node.op_type == "Div" else 1.0 / k)
    return None


def _from_torch(path: str):
    import torch
    from .policy import TorchPolicy
    model = TorchPolicy(path).model
    try:
        graph = torch.jit.freeze(model).graph                # freezing turns stored numbers into constants of the graph
    except RuntimeError:                                     # already frozen
        graph = model.inlined_graph
    known, centred = {}, {}
    for node in graph.nodes():
        a, out = [v.debugName() for v in node.inputs()], [v.debugName() for v in node.outputs()]
        kind = node.kind()
        if kind == "prim::Constant" and node.hasAttribute("value") and node.kindOf("value") == "t":
            known[out[0]] = node.t("value").detach().cpu().numpy()
        elif kind == "aten::sub" and a[1] in known:
            centred[out[0]] = known[a[1]]
        elif kind == "aten::div" and a[0] in centred and a[1] in known:
            return _pair(centred[a[0]], known[a[1]])
    return None


def training_memory(policy_path: str):
    """(average, spread) of every input during training, or None when the file does not carry them."""
    low = policy_path.lower()
    if low.endswith(".onnx"):
        return _from_onnx(policy_path)
    if low.endswith((".pt", ".pth")):
        return _from_torch(policy_path)
    return None


def distance(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Typical distance (root mean square) of `values` (rows of inputs) from the training average, in training spreads.
    Each number counts for at most 20, so that one input that never moved in training cannot decide alone."""
    z = np.abs(np.atleast_2d(values) - mean) / np.maximum(std, FLAT)
    return float(np.sqrt(np.mean(np.minimum(z, 20.0) ** 2)))


def unlike_training(env, cfg, policy, conditions, memory) -> list:
    """The observation terms that do not look like training: [{term, at, start (bool), distance, here, training}].
    First at the very start, where nothing has moved, so only the wiring can be the reason. If all is well there, the
    first moments of motion, and only the term that is furthest out: one wrong input soon upsets the others."""
    mean, std = memory
    rows = [env.reset(conditions, 0)]
    if rows[0].size != mean.size:
        return []
    for _ in range(max(1, int(round(MOVING_S / env.dt)))):
        action = np.asarray(policy(rows[-1]), dtype=float)
        if not np.isfinite(action).all():
            break
        rows.append(env.step(action))
    rows = np.array(rows, dtype=float)

    def scan(part, limit, start):
        found = []
        for (name, _), at in zip(cfg.obs_terms, cfg.term_columns()):
            d = distance(part[:, at], mean[at], std[at])
            if d > limit:
                worst = at[int(np.argmax((np.abs(part[:, at] - mean[at]) / np.maximum(std[at], FLAT)).max(axis=0)))]
                row = int(np.argmax(np.abs(part[:, worst] - mean[worst])))
                found.append({"term": name, "at": worst, "start": start, "distance": d, "here": float(part[row, worst]),
                              "training": (float(mean[worst]), float(std[worst]))})
        return sorted(found, key=lambda f: -f["distance"])
    return scan(rows[:1], FAR, True) or scan(rows, FAR_MOVING, False)[:1]


# ---------- two networks, one feeding the other ----------
def chain(first: str, second: str, at: int, samples: int = 500) -> dict:
    """Do the outputs of `first` look like what `second` was trained to receive at input number `at`?"""
    from .policy import check_finite, load_policy
    a, b = training_memory(first), training_memory(second)
    for path, m in ((first, a), (second, b)):
        if m is None:
            raise ValueError(f"{path} does not carry the averages it was trained on, so there is nothing to compare")
    policy, rng = load_policy(first), np.random.default_rng(0)
    out = np.array([np.ravel(policy(x)) for x in rng.normal(a[0], a[1], (samples, a[0].size)).astype(np.float32)], dtype=float)
    check_finite(out, f" from {first} for inputs like its training ones")
    n = out.shape[1]
    if at < 0 or at + n > b[0].size:
        raise ValueError(f"{first} gives {n} numbers, which do not fit at input {at} of {second} (it has {b[0].size} inputs)")
    mean, std = b[0][at:at + n], b[1][at:at + n]
    z = np.sqrt(np.mean(((out - mean) / np.maximum(std, FLAT)) ** 2, axis=0))
    d = distance(out, mean, std)
    far = int((z > FAR).sum())
    # one average over all outputs can hide a few that are far out, so any such output counts
    return {"distance": d, "fits": d <= FAR and far == 0, "outputs": n, "at": at, "far": far,
            "worst": [{"output": int(i), "here": (float(out[:, i].mean()), float(out[:, i].std())),
                       "training": (float(mean[i]), float(std[i]))} for i in np.argsort(-z)[:5]]}


def describe_chain(r: dict) -> str:
    head = f"The first network's {r['outputs']} outputs are typically {r['distance']:.1f} training spreads from what the second was trained on."
    if r["fits"]:
        return head + "\nThat is within what we would expect. It does not prove that the connection is right."
    lines = [head, f"{r['far']} of {r['outputs']} are far out. The furthest:", "  output   first network gives      second was trained on"]
    lines += [f"  {w['output']:>6}   {w['here'][0]:+.2f} (spread {w['here'][1]:.2f})     {w['training'][0]:+.2f} (spread {w['training'][1]:.2f})" for w in r["worst"][:r["far"] or None]]
    lines += ["", "So the outputs are probably not used the way training used them. Check, in the training code, what happens to the",
              "first network's output before the second sees it. Often it is clipped, multiplied by a spread and added to an average.",
              "Also check that --at points at the right input. This is a strong hint, not proof."]
    return "\n".join(lines)
