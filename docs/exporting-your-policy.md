# Getting your policy into fallcheck

fallcheck needs one file that turns an observation (a list of numbers) into an action (a list of numbers).
The reliable way is **ONNX**. This page shows how, and lists the mistakes that run without any error and give
a wrong answer, which are the dangerous ones.

## What fallcheck needs from your policy

1. **One input vector, one output vector.** The input is the observation in the order `obs.yaml` lists it. The output
   has one number per joint in `action.joints`. fallcheck always feeds a float32 array of shape `(1, n_inputs)`.
2. **Everything your training did to the observation is inside the file.** A running mean and standard deviation
   (for example `VecNormalize`), clipping: fallcheck only applies the per-term `scale`
   numbers from `obs.yaml`, nothing else. Stacking of past steps is the exception: if your training code or controller
   does it outside the network, write `history:` in `obs.yaml` ([how-it-works.md](how-it-works.md#a-history-of-past-steps)). If your training normalised observations and the exported file does not,
   the robot sees different numbers than it was trained on, and nothing reports it.
3. **The action is deterministic.** Export the mean of the action distribution, not a sample from it.

## From PyTorch to ONNX

`examples/export_policy.py` is a complete, tested example. The important part:

```python
model.eval()                                   # turn off training-only layers
example = torch.zeros(1, n_obs)                # shape (1, n_obs): this fixes the input size
torch.onnx.export(model, example, "policy.onnx",
                  input_names=["obs"], output_names=["action"],
                  opset_version=17, dynamo=False)
```

Put the normalisation inside `model.forward` (the example does) so it travels with the file.
The example's network is **untrained**; it only demonstrates the steps. Run it with
`python examples/export_policy.py` (needs `pip install -e ".[torch]"` in the cloned folder).

**Prefer ONNX to TorchScript.** On PyTorch 2.16.0, the version this was tested with, `torch.jit.trace` and
`torch.jit.load` were not available at all, while ONNX export and onnxruntime worked. fallcheck still accepts
TorchScript `.pt` files if your PyTorch can load them, and says so clearly if it cannot.

## If mjlab exported it: the setup is inside the file

mjlab stores joint names, default stance, motor gains, action scale and the list of observation terms in the `.onnx`.
fallcheck can start from that, with no other file:

```
fallcheck import policy.onnx --model g1.xml
```

It writes `obs.yaml` and a model with those gains, runs the policy once with no push, and **prints a note for everything
the file does not say**. Read the notes. Depending on the mjlab version the file may not carry the observation scales or
the history length (1 and none are used); it never carries the control rate (`--rate`, default 50 Hz), the physics
step (`--timestep`), the period of a walking clock (`--gait-period`, required if the policy has one) or the motors' torque
limits and armature, which come from the model you give. mjlab's own `g1.xml` has no torque limits, so use a model that
has them (Unitree's `g1_29dof.xml` from `unitree_mujoco`, for example). Numbers in the file are rounded to 3 decimals. A policy that drives
only some joints, or reads anything else (height scans, motion references), is refused. mjlab's `g1.xml` has no armature
(motor inertia) either; on the one mjlab G1 policy we tried, that model blew up in the first 0.03 s while Unitree's did not.

## Check the export before you trust it

Feed the same observation to your original model and to the exported file; the outputs must agree.
`check_against_torch` in the example does exactly that (it passes when they match to 1e-5).
Then let fallcheck check the sizes: a mismatch stops with a message like
`Size mismatch: the policy expects 45 inputs, but your observation layout builds 42: ...`.

## Other frameworks

- **Anything that can export ONNX** (PyTorch, and others with an ONNX exporter): use the same file route.
- **Anything else**: give fallcheck a Python function, `--policy my_module:my_policy`. It takes a float32 vector and
  returns a vector, for example:

  ```python
  # my_module.py
  import numpy as np
  def my_policy(obs):                  # obs: numpy float32 array, shape (n_obs,)
      return np.asarray(run_my_model(obs))   # your model, already normalising and deterministic
  ```

  I have only tested the PyTorch-to-ONNX route and plain Python functions. JAX, Brax, Stable-Baselines3 and other
  frameworks should work through one of these two routes, but I have not tried them.

## The mistakes that run without any error

| Mistake | What happens | How to catch it |
|---|---|---|
| Training used observation normalisation and the export does not | Policy sees numbers it never trained on | Compare outputs for the same observation, original vs exported |
| Exported a sampled action, not the mean | Results change from run to run for no reason | Call the exported file twice with the same input: it must give the same output |
| Joints in a different order than the policy outputs | Wrong leg gets each command | `fallcheck inspect` writes a starter file that refuses to run until you set `confirmed_order: true` |
| `obs.yaml` terms or scales differ from training | Observation is wrong in a way sizes cannot reveal | Write the terms and scales down from your training code, line by line |
| Past steps stacked in another order than in training | Same size, scrambled inputs | Check oldest or newest first, and term by term or step by step; see `history` in [how-it-works.md](how-it-works.md#a-history-of-past-steps) |
| Control rate or action scale differs from training | Policy acts too fast, too slow, too big | Copy them from your training config; the action scale can be one number or one per joint |
| Your policy needs inputs fallcheck cannot build (height scans, for example) | It cannot run | fallcheck builds `base_lin_vel`, `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`, `last_action`, `gait_phase` (a walking clock: 4 numbers from `freq_hz`, or 2 from `period`) and a constant `command`, each with a history of past steps if you ask. [Open an issue](../.github/ISSUE_TEMPLATE/new_robot_support.md) with what you need |

If your policy was trained with a velocity command as an input, add `{term: command, value: [vx, vy, yaw_rate]}` at the position the policy expects it. The value is the same in every run (use zeros to test standing still). Checked so far against one third-party policy (see `examples/playground_go1/`), not more.
