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
Wrote: fallcheck_out/runs.jsonl, fallcheck_out/report.md, fallcheck_out/report.html, fallcheck_out/worst_fall.gif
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
| shipped PPO policy | 12 falls = 4.0% (2.3% to 6.9%) | 50 falls = 16.7% (12.9% to 21.3%) |
| "do nothing" policy | 29 falls = 9.7% (6.8% to 13.5%) | 90 falls = 30.0% (25.1% to 35.4%) |

- **It beats doing nothing.** On identical conditions in the default box, all 12 falls of the trained policy also happened to the do-nothing policy,
  and 17 more happened only to the do-nothing one. Pushes of 2.5 to 3.75 N·s: 1 fall vs 10. Sideways pushes above 3 N·s (yaw within 45 degrees of 90 or 270, the dangerous direction for this narrow-stance robot):
  12 of 66 fell vs 26 of 66. Standing on flat ground with no push, it holds its torso about 1.6 cm lower than the do-nothing robot (mean height 0.205 m vs 0.221 m over seconds 2 to 5).
  The learned behaviour was not studied further than that.
- **It is far from perfect, and the box matters.** It trained in the default box, so 4.0% is a result in the box it knows. In the wider box it falls about one run in six.
  Change the box and the answer changes; that is the whole point of declaring one.
- **Training is luck-sensitive.** Three 10-minute variants were trained and the best was picked on conditions the tables never use (sampling seed 1000, 600 runs):
  15.2%, 12.0% and 4.0%, against 11.7% for doing nothing. So two of the three were *no better* than doing nothing.
  The shipped policy (the 4.0% one, seed 1) then scored 3.8% on 600 runs with sampling seed 0 and 3.3% on 600 runs with a fresh seed 2000, against 10.2% and 10.5% for the baseline.
  The selection was made under an earlier floor-friction handling (see [CHANGELOG.md](CHANGELOG.md)); every number here was re-measured after that change and moved by at most a few tenths of a percentage point.
  So do not expect `python examples/train_ppo.py` to give a good policy on every seed, or exactly this one (training stops after 10 minutes of wall-clock time, so a faster or slower machine takes a different number of steps).
  This is also a reason to check your own policies with something like fallcheck rather than trusting one training curve.

The example robot is soft, light and narrow on purpose: a stiffer, wider, heavier version never fell in the default box, which makes a dull demo.

Numbers can differ slightly on another machine, MuJoCo or onnxruntime version. Bit-for-bit replay is promised only on the same machine with the same versions.

## A real robot: Unitree Go1 from MuJoCo Menagerie

The same tool runs on the Unitree Go1 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Google DeepMind).
The model files are **not copied into this repository**. `examples/go1/setup.sh` clones Menagerie at a fixed commit into a git-ignored folder
(that script is the only place in this project that uses the network; fallcheck itself makes no network calls):

```
bash examples/go1/setup.sh        # fetch the model
bash examples/go1/run.sh          # policy + do-nothing baseline + compare, 600 runs each (about 25 s on 4 cores)
```

Credit and licence: the Go1 model is by Unitree Robotics, collected in Menagerie under the BSD-3-Clause licence
(`unitree_go1/LICENSE` in the clone). This project is not affiliated with or endorsed by Unitree Robotics or Google DeepMind.

What was set up and checked (`examples/go1/obs.yaml`):

- Same five observation terms as the example quadruped (42 inputs). Joints are mapped **by name**: the model lists its legs as FR, FL, RR, RL, the policy output order here is FL, FR, RL, RR (a test checks this).
- The default stance is the model's own `home` keyframe (hip 0, thigh 0.9, calf -1.8 rad; a test checks it). The robot stands at 0.265 m with a zero action. Control is 50 Hz on the model's 0.002 s timestep.
- The Go1 foot has friction 0.8 and `priority=1`, and MuJoCo gives the higher-priority geom's friction precedence. So the "floor friction" condition is applied to every geom that can touch the floor, not only the floor plane; otherwise it would be silently ignored on this robot.

**The default box is too small for this robot.** Pushes of 0 to 5 N·s are small for a 12.7 kg robot with stiff position gains: the do-nothing policy fell in **0 of 600** runs
(95% Wilson interval 0.0% to 0.6%, so the true rate is probably below about 0.5%, not zero), and so did the shipped policy, on two different sampling seeds (0 and 2000).
So `examples/go1/obs_wide_box.yaml` declares a wider box: pushes up to 20 N·s, slopes up to 20 degrees, payload up to 5 kg, motors up to 40% weaker. That box is a choice, picked
after a 100-run probe so that the do-nothing policy falls at a measurable rate (15% there); it is not a standard.

`examples/go1/policy.onnx` was trained with `examples/train_ppo.py` in that wide box: three seeds, 12 minutes each, about 1.85 million steps each, all three running at once on 4 cores.
On held-out sampling seed 1000 (300 runs) the three seeds fell 19.7%, **8.3%** and 19.7% of the time, against 14.3% for doing nothing, so two of the three were worse than doing nothing.
The 8.3% one (seed 2) is shipped. Fresh sampling seeds, 600 runs each, wide box:

| sampling seed | shipped policy | "do nothing" policy |
|---|---|---|
| 0 | 43 falls = 7.2% (5.4% to 9.5%) | 85 falls = 14.2% (11.6% to 17.2%) |
| 2000 | 38 falls = 6.3% (4.6% to 8.6%) | 81 falls = 13.5% (11.0% to 16.5%) |

Real `fallcheck compare` output for seed 0 (identical conditions): both fell 41, only the policy 2, only do-nothing 44, neither 513; difference **-7.0 percentage points**, paired-bootstrap interval -9.2 to -4.8.
The falls concentrate in the strongest pushes. Requested push impulse for the shipped policy:

| requested push (N·s) | runs | falls | rate | 95% interval |
|---|---|---|---|---|
| 0 to 5 | 146 | 0 | 0.0% | 0.0% to 2.6% |
| 5 to 10 | 143 | 0 | 0.0% | 0.0% to 2.6% |
| 10 to 15 | 160 | 5 | 3.1% | 1.3% to 7.1% |
| 15 to 20 | 151 | 38 | 25.2% | 18.9% to 32.6% |

![A Go1 being pushed and falling over](docs/go1_worst_fall.gif)

*The fastest fall of the seed-0 run: run 70, 0.76 s in, a 16.56 N·s push requested (19.88 delivered) at 0.54 s, a 10.7 degree slope, 1.57 kg payload, friction 0.76, motors 16.1% weaker.*

Caveats: the policy was trained in the same box it is tested in, a 12-minute PPO run is not a tuned locomotion policy (it only has to stand), and the Go2 and other robots have not been tried.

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
B fell in 29/300 runs = 9.7%  (95% Wilson interval 6.8% to 13.5%)

On the same 300 conditions:  fell under both: 12   only A: 0   only B: 17   neither: 271

Difference (A minus B): -5.7 percentage points, 95% paired-bootstrap interval -8.3 to -3.3
The interval does not include zero: in this box, B fell more often.
This compares the policies inside the declared box, in simulation. It says nothing about conditions outside it.
```

Add `--by-condition` to see where one policy beats the other, in each of 4 equal bins of each condition (paired, with an interval per bin).
Real output for the same two Go1 policies, first rows:

```
condition           range            runs    A    B   A-B points  95% interval
push_impulse          0.00 to 5.00    146    0    0   no falls in either policy
push_impulse          5.00 to 10.00   143    0    0   no falls in either policy
push_impulse         10.00 to 15.00   160    5   25    -12.5*     -18.1 to -7.5
push_impulse         15.00 to 20.00   151   38   60    -14.6*     -20.5 to -8.6
...
28 bins were compared, so about 1.4 would look different by chance alone even if the two policies were identical; 26 were flagged.
```

Here the trained policy is better in every bin that has falls, which is the unsurprising case. The point of the table is the other case: a retrained policy that is better overall but worse in one band. With 28 bins, a single flagged bin is a lead to check, not a finding, and the output says so.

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

Start with `fallcheck inspect --model my_robot.xml --write obs.yaml`. It reads the model, lists the floating base, the joints that have exactly one actuator and their default angles, and which control rates fit the physics timestep, then writes a *starter* `obs.yaml`. **It lists the joints in the model's order, which may not be your policy's output order.** (On the Go1 the model lists FR, FL, RR, RL while the example policy outputs FL, FR, RL, RR. Run that policy with the starter file unedited and it would run without any error, but the legs would get the wrong commands.) Because nothing can detect that automatically, the starter file has `confirmed_order: false` and fallcheck refuses to run until you reorder the joints to your policy's order and set it to `true`. Then check the scales and the action scale against how your policy was trained.


- **Model:** any MuJoCo MJCF `.xml` with a floating base (a free joint), a plane for the floor, and one actuator per controlled joint.
- **Policy:** `.onnx` (onnxruntime; recommended), a TorchScript `.pt` (`pip install "fallcheck[torch]"`; not loadable on PyTorch 2.16.0, which has no `torch.jit.load`), or a Python function `module:function`. How to export your own policy, and the mistakes that run without any error: [docs/exporting-your-policy.md](docs/exporting-your-policy.md).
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
| `examples/` | `quadruped.xml` (written from scratch), `obs.yaml`, `train_ppo.py` (about 150 lines), pre-trained `policy.onnx`, `quickstart.sh`; `go1/` (setup script, YAMLs and policy for the Menagerie Go1) |
| `docs/how-it-works.md` | a beginner-friendly lesson: policies, observations, impulse and momentum, intervals |
| `docs/exporting-your-policy.md` | getting your own policy into ONNX, and the mistakes that give wrong answers silently |
| `tests/` | `pytest` suite (Wilson interval, impulse at 50 Hz, determinism, size checks, end-to-end) |

To retrain the example policy: `pip install ".[torch]" onnx` then `python examples/train_ppo.py --minutes 10` (try `--seed 0` to see how much the seed matters).

## Roadmap

- More observation terms and robots (the Unitree Go2 and others from MuJoCo Menagerie).
- Optional noise on observations and actions.

Want automatic search for the rarest failures and the smallest failing case? Join the waitlist: WAITLIST_URL_PLACEHOLDER

## License

Apache-2.0. See [LICENSE](LICENSE). The example robot and the example policies were written for this repository.
The Unitree Go1 model is not included; it is fetched from MuJoCo Menagerie and keeps its own BSD-3-Clause licence (see above).
No telemetry, no accounts, and no network calls from the tool (only `examples/go1/setup.sh` runs `git clone`).
