# Changelog

## Unreleased

- Fixed, from the first outside tester: `inspect` and `why` warn when every default angle is 0; a fall before the push now has its replay; `--runs 1` no longer claims a bound of 300%.
- Fixed: with `.onnx` policies that keep their weights in a separate `.onnx.data` file, `gate --baseline-ref` could not load the old version, and a change only in that file was reported as "did not change".
- `compare` and `replay` also notice changes in files the model XML includes (`model_includes_hash` in `runs.jsonl`; older files lack it).
- MuJoCo warnings are silenced only during fallcheck's own physics calls, not for the whole Python process.
- The `compare --html` page gives the rule-of-three bound when no condition separated the two.
- `gate` is an error (exit 2), not a pass, when more than 2% of either version's runs blow up the simulator.
- When no condition made only one of two policies fall, `gate` and `compare` say so and give a rule-of-three bound, not "0.0 to 0.0".
- MuJoCo's blow-up warnings no longer flood the terminal or write `MUJOCO_LOG.TXT`; a blown-up probe no longer says a condition had "NO EFFECT".
- Plain errors for a NaN first network in `chain`, a broken `obs.yaml` in `why`, and bad input to `import` from `.onnx`.
- `compare` refuses runs given a different command, and warns when the robot model, robot settings or MuJoCo version differ.
- **Delays.** `delay: {observation_steps: 1, action_steps: 1}` delays what the policy sees and what the motors get, in whole control steps; `why` tries it.
- `fallcheck import policy.onnx --model robot.xml` reads the joint order, stance, gains and action scale that mjlab writes inside the file, and prints what the file does not say.
- **Observation history.** A term can carry its last steps (`history: {steps: 5}`), oldest or newest first, term by term or frame by frame. `import` reads it from `deploy.yaml`.
- `action.scale` can be one number per joint. `gait_phase` can be a 2-number clock (`period:`) as well as the 4-number one (`freq_hz:`). `why` and `import` handle both, and say in plain words when a policy's size does not fit the layout.
- **`fallcheck chain`**: does one network's output look like what the next was trained to receive? It now says it does not as soon as any one output is far out, not only when the average is.
- `why` also names the inputs that look nothing like the averages stored in the policy file. Reading them from `.onnx` uses the `onnx` package, which is now a dependency.
- **Behaviour change:** weak motors now also lower torque limits written on joints, as on the Unitree G1. Old runs with weak motors on such models will not replay the same, and their falls were measured with the joint limits at full strength.
- Fixed: an unexpected error left with exit code 1, which `gate` and the GitHub check read as "the new policy falls more". It now exits 2 with one line; set `FALLCHECK_DEBUG=1` for the traceback.
- Fixed: when the simulator blew up, MuJoCo reset the robot and the run could count as "did not fall". Such runs now count as falls, are marked `blew_up` in `runs.jsonl`, and are reported. Older runs files still load; their blown-up runs cannot be told apart and may replay differently.
- A model that drives a joint with a torque or velocity motor is refused (it was silently fed joint angles).
- Fixed: a policy returning NaN or inf was counted as falls. It is now an error.
- `compare` refuses runs made with a different fall rule, episode length, push window or noise, and warns when the control settings differ. `--names` also applies to the text, and two files with the same name are shown with their folder. `compare --html` leaves out a replay that does not reproduce the stored result.
- `replay` says when the joint order differs from the run's.
- Plain messages for common mistakes in `obs.yaml`, `deploy.yaml`, policy files and `--out`. Printed commands are quoted, so paths with spaces work.

- **`fallcheck why`**: the policy walked in training and falls here. Runs it undisturbed, undoes the usual wiring mistakes one at a time, and lists the single changes that make it walk (docs/why.md).

- `fallcheck import deploy.yaml --model go2.xml` writes the observation layout and the motor gains from the file a Unitree controller reads (unitree_rl_lab, mjlab), and with `--policy` checks the wiring by running it unpushed.

- `compare --html` writes one page to send: both policies by push direction, and the replay of a push only one survived. `gate` writes it as `compare.html`.

- Before a campaign, each condition is set to two values and the simulations compared. One that changes nothing is reported as NOT TESTED and left out of the breakdown; the report otherwise says which conditions were checked.

- The report names the policy and model it tested, and says push directions in words (front-left, back-right, ...) as well as degrees.

- Fixed: `report.html` and `report.md` showed a wrong confidence interval (the last condition's range) since the walking-robot change. The terminal output and `runs.jsonl` were right; `fallcheck report runs.jsonl` rewrites a correct report.

- `run` and `gate` say so when the push window is not a whole number of control steps (the push applied then differs from the push requested), and `inspect --write` starts with one that is. Existing results are unchanged.
- New example: a Unitree Go2 walking with a load, an older and a newer policy compared on identical conditions (docs/go2-example.md).
- **Walking robots.** New observation term `gait_phase`; `joint_pos` and `joint_vel` can name their own `joints:`; `base_ang_vel` can be measured at a site; `robot.keyframe`, `push.body` and `fall.body`. New example: a Unitree G1 humanoid (docs/g1-example.md).
- Fixed: the floor friction condition did nothing on models that list their contacts as `<pair>`.
- Fixed: the report crashed when a condition was held at a single value.
- Replays of tall robots keep the head clear of the numbers at the top.
- **New: `fallcheck gate`, and a GitHub check that runs it.** It tests a new policy against the last version on the same conditions and exits 1 if the new one falls more. "More" is decided by an exact sign test on the conditions where only one of the two fell. `action.yml` runs it on every pull request, taking the last version from the base branch. See docs/github-check.md.
- **Security:** `fallcheck replay` no longer runs a Python policy (`module:function`) because a runs file names it. A file from someone else could have run code of their choosing. Name it yourself with `--policy` if you trust it. ONNX and TorchScript policies replay as before.
- Added `NOTICE`, `TRADEMARKS.md` and `SECURITY.md`, and a sign-off line for contributions. The licence is unchanged (Apache-2.0).
- A web page (`docs/index.html`): 600 recorded Go1 runs you scroll through. The tool itself is unchanged.
- The replay GIF is easier to read: a light studio with a grid on the floor, one shadow, smoother edges, half speed, and the camera fits the size of the robot. The physics is unchanged (replay still matches bit for bit).
- The report shows the per-condition charts three across with ranges on the axis and the numbers folded away. `fallcheck run` ends by saying which file to open and how to replay a fall.
- README starts with the replay, three commands and the report.
- Fixed: `uv run` failed to resolve dependencies. The package said it supports Python 3.10, but the pinned MuJoCo 4.2.0 needs 3.11, so `requires-python` is now `>=3.11`.
- The report page and the replay GIF are redesigned. The page opens with the answer over a pixel-art sky, shows the falls as dots, puts the worst fall's conditions in chips with a copyable replay command, and orders the per-condition charts by how much they change the result. It still works offline as one file. The replay is 640 x 480, seen from the side so the push crosses the picture, with a push arrow, a result band and a timeline, and the last frame holds. No new dependencies.
- `fallcheck record runs.jsonl` checks a runs file against the record format (docs/record-format.md): it re-draws every run's conditions from the seeds and the box, so a file that was edited or not sampled uniformly is flagged. `--share` writes a copy with local file paths removed. New `record_format` field in `meta`.
- New observation term `base_lin_vel`: the base's linear velocity in the body frame, or at a named site (`{term: base_lin_vel, site: imu}`) like an IMU velocimeter.
- `examples/playground_go1/`: runs a third-party MuJoCo Playground Go1 policy (not trained here). The files are downloaded at a fixed revision with SHA-256 checks. A layout check commands 0.5 m/s forward and measured 0.46 m/s. A test covers it when the files are present.
- `examples/quickstart.py` and `examples/go1/run.py`: the same examples without bash, for Windows, macOS and Linux (the README now uses them; the `.sh` files remain). CI runs the quickstart end to end. Tested here on Linux only.
- **report.html rewritten around a plain answer.** It now opens with "N of M runs fell", a strip with one square per run, and a "What stands out" section that names the range of a condition where the robot fell clearly more than elsewhere (the 95% interval of that range lies entirely above the interval of all other runs; ranges with fewer than 3 falls are never reported). The seven per-condition charts and the test box moved into collapsed sections. The old text referred to "the test box above" although none was shown; the box is now listed.
- New observation term `command`: a constant list of numbers (for example a velocity command of zeros) added to the observation. Tested on the example robot only.
- `--runs 0` and a missing model file give a clear error instead of a traceback. Progress prints a plain line every 10% when output is not a terminal. "1 fall" instead of "1 falls".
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
