# Changelog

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
