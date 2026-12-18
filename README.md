# fallcheck

**Push, tilt and load a simulated robot hundreds of times, and find out how often it falls, with an honest 95% interval and a replay of the worst fall.**

![A quadruped being pushed and falling over, with the test conditions printed on the frame](docs/worst_fall.gif)

*The fastest fall out of 300 runs of the example policy. Conditions are drawn on the frame.*

## Why

You can't unit-test a neural network. A robot policy can walk or stand perfectly in every run you tried and still fall over
from one push it never saw. Looking at a few videos won't show you that. Counting does: run it hundreds of times under
conditions spread evenly over a range you declare, and see how often it ends up on the floor.

fallcheck does that for MuJoCo robots and tells you how sure you can be of the count.

## Quickstart (3 commands)

```
git clone https://github.com/Davuddevelop/fallcheck && cd fallcheck
pip install -e .
bash examples/quickstart.sh
```

That checks a pre-trained policy on an example quadruped (300 runs, a few seconds), then opens the report.
(Once the package is on PyPI, `pip install fallcheck` works too; the examples live in this repository.)

On a headless Linux machine, rendering the replay needs OpenGL libraries: `sudo apt install libegl1 libgl1-mesa-dri`.
If rendering is unavailable, fallcheck still writes all the numbers and just skips the GIF.

Use it on your own robot:

```
fallcheck run --model my_robot.xml --policy policy.onnx --obs obs.yaml --runs 300
fallcheck replay fallcheck_out/runs.jsonl --run 42
fallcheck report fallcheck_out/runs.jsonl
fallcheck compare out_a/runs.jsonl out_b/runs.jsonl     # two policies, same conditions
```

or from Python:

```python
from fallcheck import check
result = check("my_robot.xml", "policy.onnx", "obs.yaml", runs=300)
print(result.falls, result.n, result.interval)
```

(If you call `check` from a script, put it under `if __name__ == "__main__":`, because it starts worker processes.)

## Example output

This is the real output of `bash examples/quickstart.sh` on the example robot and the shipped policy (4 CPU cores):

```
12 falls in 300 runs = 4.0%   (95% Wilson interval 2.3% to 6.9%)
This is a measured rate inside the declared test box, in simulation. It is not a safety proof.
Wrote fallcheck_out/report.html (and report.md, runs.jsonl, worst_fall.gif)
```

The 300 runs took about 5 seconds. The report breaks the falls down by condition. For the push impulse that you request:

| requested push (N·s) | runs | falls | rate | 95% interval |
|---|---|---|---|---|
| 0.00 to 1.25 | 73 | 0 | 0.0% | 0.0% to 5.0% |
| 1.25 to 2.50 | 65 | 0 | 0.0% | 0.0% to 5.6% |
| 2.50 to 3.75 | 84 | 1 | 1.2% | 0.2% to 6.4% |
| 3.75 to 5.00 | 78 | 11 | 14.1% | 8.1% to 23.5% |

And it saves the fastest fall as a GIF (the one above): run 132, which fell 0.82 s into the episode, with a push of 3.54 N·s
requested (4.25 delivered) and a 9.1 degree slope. `fallcheck replay runs.jsonl --run 132` runs exactly that case again.

### What this example teaches, honestly

The example policy was trained with `examples/train_ppo.py` (10 minutes of CPU, plain PPO) in the same box that fallcheck tests in by default.
Next to it is a "do nothing" policy (`examples/policies.py:zero`: every joint stays at its default stance) as a baseline.
Same seeds and same 300 conditions for both, with a second, wider box (`examples/obs_wide_box.yaml`: pushes up to 8 N·s, slopes up to 15 degrees, payload up to 3 kg, motors up to 25% weaker):

| | default box (`obs.yaml`) | wider box (`obs_wide_box.yaml`) |
|---|---|---|
| shipped PPO policy | 12 falls = 4.0% (2.3% to 6.9%) | 51 falls = 17.0% (13.2% to 21.7%) |
| "do nothing" policy | 30 falls = 10.0% (7.1% to 13.9%) | 91 falls = 30.3% (25.4% to 35.8%) |

- **It beats doing nothing.** On identical conditions in the default box, all 12 falls of the trained policy also happened to the do-nothing policy,
  and 18 more happened only to the do-nothing one. Pushes of 2.5 to 3.75 N·s: 1 fall vs 10. Sideways pushes above 3 N·s (the dangerous direction for this narrow-stance robot):
  12 of 66 fell vs 27 of 66. In one standing episode it holds its torso about 2 cm lower than the do-nothing robot (0.206 m vs 0.229 m) with unequal hip angles.
  I did not study the learned behaviour any further than that.
- **It is far from perfect, and the box matters.** It trained in the default box, so 4.0% is a result in the box it knows. In the wider box it falls about one run in six.
  Change the box and the answer changes; that is the whole point of declaring one.
- **Training is luck-sensitive.** I trained three 10-minute variants and picked the best using conditions the README never uses (sampling seed 1000).
  The same settings with another random seed gave a policy that was *no better* than doing nothing (12.3% vs 11.7% in 600 held-out runs).
  The shipped policy (seed 1) then scored 3.8% on 600 runs with seed 0 and 3.5% on 600 runs with a fresh seed 2000, against 10.3% for the baseline in both.
  So do not expect `python examples/train_ppo.py` to give a good policy on every seed, or exactly this one (training stops after 10 minutes of wall-clock time, so a faster or slower machine takes a different number of steps).
  This is also a reason to check your own policies with something like fallcheck rather than trusting one training curve.

The example robot is soft, light and narrow on purpose: a stiffer, wider, heavier version never fell in the default box, which makes a dull demo.

Numbers can differ slightly on another machine, MuJoCo or onnxruntime version. Bit-for-bit replay is promised only on the same machine with the same versions.

## How it works

1. **You describe the setup** in a YAML file: what the policy sees (the *observation layout*: which terms, in which order, with which scales),
   how its output becomes joint targets (`target = default angle + scale × action`), the control rate (default 50 Hz), and the *test box*.
2. **fallcheck draws N random cases** from the box. Every condition is sampled uniformly, independently, in its range:

   | condition | unit | default range |
   |---|---|---|
   | push to the torso | N·s (requested impulse) | 0 to 5 |
   | push direction | degrees | 0 to 360 |
   | push time | s | 0.5 to 1.5 |
   | ground slope | degrees | 0 to 10 |
   | extra payload on the torso | kg | 0 to 2 |
   | floor friction | coefficient | 0.5 to 1.0 |
   | motor weakness | % torque lost | 0 to 15 |

3. **Each case is simulated for 5 s** in MuJoCo with your policy in the loop. A **fall** is the torso tilting more than 35 degrees
   or dropping below a robot-specific height, for at least 0.3 s. All settings are in the YAML.
4. **You get** the fall rate with a 95% Wilson interval, a 4-bin breakdown per condition, a GIF of the worst fall, `report.md`, a
   self-contained `report.html`, and `runs.jsonl` with every run's conditions and seeds.

### Comparing two policies

To ask "is policy A better than policy B?", run both on the **same conditions** (same `--seed-sampling`, `--runs` and box) and compare the two `runs.jsonl` files:

```
fallcheck run --model examples/quadruped.xml --policy examples/policy.onnx   --obs examples/obs.yaml --out out_a
fallcheck run --model examples/quadruped.xml --policy examples.policies:zero --obs examples/obs.yaml --out out_b
fallcheck compare out_a/runs.jsonl out_b/runs.jsonl
```

Real output for the shipped policy against the do-nothing baseline (300 runs each):

```
A: policy.onnx
B: examples.policies:zero

A fell in 12/300 runs = 4.0%  (95% Wilson interval 2.3% to 6.9%)
B fell in 30/300 runs = 10.0%  (95% Wilson interval 7.1% to 13.9%)

On the same 300 conditions:  fell under both: 12   only A: 0   only B: 18   neither: 270

Difference (A minus B): -6.0 percentage points, 95% paired-bootstrap interval -9.0 to -3.3
The interval does not include zero: in this box, B fell more often.
This compares the policies inside the declared box, in simulation. It says nothing about conditions outside it.
```

Pairing matters: because both policies see identical conditions, luck of the draw cancels, and only the runs where exactly one policy fell
("only A", "only B") carry information. `compare` refuses files that were not run on identical conditions. The interval comes from a paired bootstrap
(resampling the runs); see [docs/how-it-works.md](docs/how-it-works.md). Comparing in a declared box says nothing about conditions outside it.

### Requested versus delivered push (please read this)

A push is applied as a constant force over a short window (default 0.05 s), so force = requested impulse ÷ window. But the policy
and the push are stepped every 20 ms (at 50 Hz), and the simulator decides "is the push on?" once at the start of each step.
A 50 ms window therefore covers either 2 or 3 step starts. Example, a request of 3.0 N·s (force 60 N):

- push starts at 0.495 s: steps at 0.50, 0.52, 0.54 are "on": 3 × 0.02 s × 60 N = **3.6 N·s delivered** (120%)
- push starts at 0.505 s: steps at 0.52, 0.54 are "on": 2 × 0.02 s × 60 N = **2.4 N·s delivered** (80%)

So a "3 N·s push" is really between 2.4 and 3.6 N·s. fallcheck records both numbers for every run, prints both on the replay,
and groups the tables by the *requested* value (the one you control). Details: [docs/how-it-works.md](docs/how-it-works.md).

### Reproducible by design

Sampling, the simulator and the policy each have their own seed (`--seed-sampling`, `--seed-sim`, `--seed-policy`), because one
global seed hides which part changed a result. `fallcheck replay` re-runs one case from `runs.jsonl` and checks that the result
matches the stored one exactly (including a hash of the final robot state). Every report prints the MuJoCo, Python and
fallcheck versions and a hash of the configuration. MuJoCo is pinned to an exact version in `pyproject.toml`.

`runs.jsonl` records the paths of the model, policy and config files you used. Look at them before you share the file.

### Your policy and your robot

- **Model:** any MuJoCo MJCF `.xml` with a floating base (a free joint), a plane for the floor, and one actuator per controlled joint.
- **Policy:** `.onnx` (onnxruntime), a TorchScript `.pt` (`pip install "fallcheck[torch]"`), or a Python function `module:function`.
- **Observation terms** it can build: `base_ang_vel`, `projected_gravity`, `joint_pos` (relative to the default stance), `joint_vel`, `last_action`.
  If your policy needs something else, [open an issue](.github/ISSUE_TEMPLATE/new_robot_support.md).
- Mismatches are the most common silent bug, so sizes are checked and unknown YAML keys are errors. For example:
  `Size mismatch: the policy expects 45 inputs, but your observation layout builds 42: base_ang_vel(3) + projected_gravity(3) + joint_pos(12) + joint_vel(12) + last_action(12) = 42`.

## What it does not do

- **It measures how often a robot falls inside the box you declare. It does not prove that a robot or a policy is safe.**
  The tool finds falls; it cannot show that there are none. Zero falls in 300 runs means "probably below about 1%", not "zero"
  (fallcheck prints this rule of three for you).
- **It does not search for rare failures.** Sampling is uniform on purpose, because that is what makes "falls ÷ runs" a fair estimate.
  A failure that happens once in ten thousand cases will usually not show up in 300 runs.
- **A simulator is not the real robot.** Real motors, floors, sensors, delays and wear are not modelled here.
- The interval covers sampling luck only. It does not cover a wrong model or a wrong fall rule.

## Repository map

| | |
|---|---|
| `src/fallcheck/` | the tool (about 1,000 lines): `stats`, `config`, `sampling`, `sim`, `policy`, `runner`, `replay`, `report`, `cli` |
| `examples/` | `quadruped.xml` (written from scratch), `obs.yaml`, `train_ppo.py` (about 150 lines), pre-trained `policy.onnx`, `quickstart.sh` |
| `docs/how-it-works.md` | a beginner-friendly lesson: policies, observations, impulse and momentum, intervals |
| `tests/` | `pytest` suite (Wilson interval, impulse at 50 Hz, determinism, size checks, end-to-end) |

To retrain the example policy: `pip install ".[torch]" onnx` then `python examples/train_ppo.py --minutes 10` (try `--seed 0` to see how much the seed matters).

## Roadmap

- More observation terms and robot examples (e.g. from MuJoCo Menagerie).
- Per-condition breakdown inside `fallcheck compare` (which conditions does A fix, and which does it make worse?).
- Optional noise on observations and actions.

Want automatic search for the rarest failures and the smallest failing case? Join the waitlist: WAITLIST_URL_PLACEHOLDER

## License

Apache-2.0. See [LICENSE](LICENSE). The example robot and the example policy were written for this repository.
No telemetry, no network calls, no accounts.
