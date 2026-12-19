# Changelog

## Unreleased

- README shortened to the essentials; the long example write-ups moved to `docs/example-results.md`, `docs/go1-example.md` and `docs/comparing-policies.md` (numbers unchanged). The "training is luck-sensitive" paragraph was reworded.
- `docs/exporting-your-policy.md` and `examples/export_policy.py` (tested): how to export a PyTorch policy to ONNX with its normalisation inside, how to check the export, and the silent mistakes. TorchScript loading now gives a clear error on a PyTorch without `torch.jit.load` (2.16.0), and the docs recommend ONNX.
- `fallcheck compare --by-condition`: the paired comparison inside each of 4 bins of each condition, with a note on how many bins would be flagged by chance alone. Bins where neither policy fell say so instead of showing an interval.
- `fallcheck inspect --model robot.xml [--write obs.yaml]`: lists the floating base, the joints with exactly one actuator and their default angles, and the control rates that fit the timestep, and writes a starter `obs.yaml` (never overwrites a file). The starter file has `action.confirmed_order: false`, and every command refuses to use it until a human sets it to true, because the model's joint order may differ from the policy's output order and a mismatch runs without any error.
- Example for the Unitree Go1 from MuJoCo Menagerie (`examples/go1/`): a setup script that clones the model at a fixed commit (nothing is copied into this repository), `obs.yaml`, a wider-box `obs_wide_box.yaml`, a trained `policy.onnx`, and `run.sh`. Menagerie and Unitree Robotics are credited in the README.
- **Behaviour change:** the floor-friction condition now applies to every geom that can touch the floor, not only the floor plane. On robots whose feet have higher friction or `priority` than the floor, the old behaviour ignored the condition. Contacts of the other leg geoms now change too, so a `runs.jsonl` written by an earlier version does not replay bit-for-bit. The fall outcomes of the example policy on 300 runs were unchanged, but fall times, tilts and final-state hashes were not, and the README numbers were re-measured.
- `fallcheck run` now lists only the files that were really written, and says so when no replay GIF was written (`--no-render`, or rendering failed). A stale `worst_fall.gif` from an earlier run is removed.
- README and docs reworded to a neutral voice.

## 0.1.0

First release.

- `fallcheck run / replay / report` and `from fallcheck import check`.
- MuJoCo MJCF robots; policies as ONNX, TorchScript, or `module:function`.
- Test box with 7 uniformly sampled conditions: push impulse, push direction, push time, slope, payload, floor friction, motor weakness.
- Requested and delivered push impulse are both recorded and reported.
- Fall rate with a 95% Wilson interval, the rule of three for zero falls, and a 4-bin breakdown per condition.
- Replay of the worst fall as a GIF; `report.md` and a self-contained `report.html`; `runs.jsonl` with every run's conditions and seeds.
- Separate seeds for sampling, simulator and policy; bit-for-bit replay on the same machine and MuJoCo version.
- `fallcheck compare`: two policies on identical conditions, with a paired bootstrap interval for the difference.
- Example: a small quadruped, a ~200-line PPO trainer, and a pre-trained ONNX policy.
