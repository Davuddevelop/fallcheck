# How to turn a trained PyTorch policy into the file fallcheck needs. Meant to be READ and copied from.
#
#   python examples/export_policy.py            (needs: pip install "fallcheck[torch]" onnx)
#
# The network below is UNTRAINED (random weights). It exists only to show the export steps. Replace `Policy`
# and the weights with your own. Three things must be true of what you export:
#   1. It takes ONE vector of numbers (the observation, in the order your obs.yaml lists) and gives ONE vector
#      (one number per joint). fallcheck always feeds it a float32 batch of size 1.
#   2. Anything your training did to the observation (a running mean/std, "VecNormalize", clipping) is INSIDE the
#      exported model, because fallcheck only applies the per-term `scale` numbers from obs.yaml.
#   3. It returns the deterministic action (the mean of the action distribution), not a random sample from it.
# Export to ONNX, not TorchScript: on PyTorch 2.16.0 (the version this was tested with) torch.jit.trace and
# torch.jit.load were not available at all, while ONNX export and onnxruntime worked.
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

N_OBS, N_ACT = 42, 12            # the Go1 / example layout: 3 + 3 + 12 + 12 + 12 inputs, 12 joints


class Policy(nn.Module):
    """Your trained network, wrapped so the normalisation travels with it."""

    def __init__(self, n_in=N_OBS, n_out=N_ACT, hidden=64):
        super().__init__()
        # Numbers saved by your training run. Here they are placeholders (mean 0, std 1 = "do nothing").
        self.register_buffer("obs_mean", torch.zeros(n_in))
        self.register_buffer("obs_std", torch.ones(n_in))
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, n_out))

    def forward(self, obs):                                  # obs: (batch, n_in) float32
        x = (obs - self.obs_mean) / (self.obs_std + 1e-8)    # requirement 2: normalisation lives in here
        return self.net(x)                                   # requirement 3: the mean action, no sampling


def export_onnx(model: nn.Module, path: str, n_in: int = N_OBS):
    model.eval()                                             # switch off dropout and similar training-only layers
    example = torch.zeros(1, n_in)                           # shape (1, n_in): this fixes the input size n_in
    torch.onnx.export(model, example, path, input_names=["obs"], output_names=["action"], opset_version=17,
                      dynamo=False)         # the classic exporter: no extra packages needed


def check_against_torch(model: nn.Module, onnx_path: str, n_in: int = N_OBS):
    """Run the same observation through PyTorch and through the exported file: they must agree."""
    from fallcheck.policy import load_policy
    pol = load_policy(onnx_path)
    assert pol.in_dim == n_in, f"exported model expects {pol.in_dim} inputs, not {n_in}"
    obs = np.random.default_rng(0).normal(size=n_in).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(obs[None, :]))[0].numpy()
    got = pol(obs)
    assert np.allclose(expected, got, atol=1e-5), f"outputs differ by {np.abs(expected - got).max():.2e}"
    return pol.in_dim, pol.out_dim


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exported", help="folder for the exported files")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    m = Policy()                                             # <- load your own weights here: m.load_state_dict(...)
    export_onnx(m, os.path.join(out, "policy.onnx"))
    n_in, n_out = check_against_torch(m, os.path.join(out, "policy.onnx"))
    print(f"wrote {out}/policy.onnx ; takes {n_in} numbers, gives {n_out}; matches PyTorch")
    print("This network is untrained. Use the same steps on your own policy.")
