# fallcheck

![How often does your robot fall? A field of small robot dogs under a pixel sunset](docs/site/card.png)

**Your policy walked in training and falls in MuJoCo. fallcheck looks for the one change that makes it walk. Then it pushes the robot hundreds of times and tells you how often it still falls.**

```
fallcheck import deploy.yaml --model go2.xml --policy policy.onnx     # from the file your training wrote
fallcheck why --model fallcheck_import/model.xml --policy policy.onnx --obs fallcheck_import/obs.yaml
```

```
With nothing done to it, it falls after 0.90 s. That is not about robustness: something is wired differently from training.
...
2 different single changes make it walk, the smoothest walk first:
  1. [action scale] action scale 2 -> 0.5
```

*From a working Go2 policy that we broke on purpose. What it tries, what it misses and how it was tested: [docs/why.md](docs/why.md).*

If your policy file carries its training averages, `why` also names inputs that look nothing like training. One network feeding another? `fallcheck chain first.pt second.pt --at 64` checks the connection.

![A simulated Unitree Go1 is pushed from the side and falls, with the test conditions on the frame](docs/go1_worst_fall.gif)

*The fastest fall in 600 simulated runs of the example Go1 policy, at half speed. The push shown is the requested one.*

```
git clone https://github.com/Davuddevelop/fallcheck && cd fallcheck
pip install -e .                      # Python 3.11 or newer
python examples/quickstart.py         # 300 runs, a few seconds, opens the report
```

With [uv](https://docs.astral.sh/uv/): `uv venv && uv pip install -e . && uv run python examples/quickstart.py`

![The top of a report: how many runs fell, one dot per run, and what stands out](docs/report.png)

*The report for the Go1 runs above.*

## Why

You can't unit-test a neural network. A robot policy can stand perfectly in every run you tried and still fall over from one push it never saw.
A few videos won't show you that. Counting does: run it hundreds of times under conditions spread evenly over a range you declare, and see how often it ends up on the floor.
fallcheck does that for MuJoCo robots and tells you how sure you can be of the count.

## What the quickstart prints

It checks a pre-trained policy on a small example quadruped:

```
12 falls in 300 runs = 4.0%   (95% Wilson interval 2.3% to 6.9%)
This is a measured rate inside the declared test box, in simulation. It is not a safety proof.
```

11 of those 12 falls are at the hardest requested pushes, 3.75 to 5 N·s; the report shows this for every condition.

On a headless Linux machine, drawing the replay needs `sudo apt install libegl1 libgl1-mesa-dri`. Without it you still get all the numbers, just no GIF.
Numbers can differ slightly on another machine or MuJoCo version.

## Try it on a real robot

The same tool runs on the Unitree Go1 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (the model is downloaded by a script, not copied here):

```
python examples/go1/run.py   # needs git: downloads the model, then 600 runs each for the policy and a do-nothing baseline, about 25 s
```

The same commands work on Windows, macOS and Linux (the `.sh` versions are still there for bash). Result: the example policy fell 43 times in 600 (7.2%, interval 5.4% to 9.5%); a robot that does nothing fell 85 times (14.2%). Details, and why the test box had to be widened for this robot: [docs/go1-example.md](docs/go1-example.md).

### Your own Go2 policy

If your training wrote a `params/deploy.yaml` (unitree_rl_lab, mjlab), you do not have to write the config:

```
fallcheck import deploy.yaml --model go2.xml --policy policy.onnx
```

A policy exported by mjlab carries its setup inside the `.onnx`, so `fallcheck import policy.onnx --model g1.xml` works without the yaml ([what it cannot know](docs/exporting-your-policy.md#if-mjlab-exported-it-the-setup-is-inside-the-file)).

It says what it could not express, and runs the policy once with no push so a wiring mistake shows before any fall rate does.

### A Unitree Go2 with a load

`python examples/go2/run.py` compares an older and a newer Go2 walking policy on the same pushes and loads:
[docs/go2-example.md](docs/go2-example.md).

### A walking humanoid

`python examples/g1/run.py` runs a third-party Unitree G1 walking policy: [docs/g1-example.md](docs/g1-example.md).

`bash examples/unitree_g1/setup.sh` downloads Unitree's own G1 walking policy (29 joints, the last 5 steps of every input) and prints the two commands that import and test it.

### A policy fallcheck did not train

`python examples/playground_go1/run.py` downloads a Go1 walking policy made by a third party (MuJoCo Playground, trained with JAX/Brax, MIT licence, by "happynood" on Hugging Face; the files are fetched at a fixed revision and checksummed, not copied here) and runs it through fallcheck.
Its observation has 48 numbers, including a velocity command and body velocity, so it uses the `base_lin_vel` and `command` inputs. As a layout check, the script commands it to walk at 0.5 m/s and measures what happens: it moved at 0.46 m/s. A wrong layout would not walk.
Fall rates from this policy are not published here: the policy is someone else's research artifact, trained for a different purpose, and its author has not seen these tests.

## Use it on your own robot

```
fallcheck inspect --model my_robot.xml --write obs.yaml      # list the joints, write a starter layout
fallcheck run --model my_robot.xml --policy policy.onnx --obs obs.yaml --runs 300
fallcheck replay fallcheck_out/runs.jsonl --run 42           # re-run one case exactly
fallcheck compare out_a/runs.jsonl out_b/runs.jsonl          # two policies, same conditions
```

or from Python:

```python
from fallcheck import check

if __name__ == "__main__":      # needed: check() starts worker processes
    result = check("my_robot.xml", "policy.onnx", "obs.yaml", runs=300)
    print(result.falls, result.n, result.interval)
```

- **Model:** a MuJoCo `.xml` with a floating base (a free joint), a plane for the floor, and one actuator per controlled joint.
- **Policy:** an ONNX file (recommended), a TorchScript `.pt`, or a Python function `module:function`. How to export yours, and the mistakes that run without any error: [docs/exporting-your-policy.md](docs/exporting-your-policy.md).
- **What the policy can see:** `base_lin_vel` (optionally measured at a named site, like an IMU), `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`, `last_action`, `gait_phase` (a walking clock), joints the policy reads but does not drive (`joints:` on `joint_pos` and `joint_vel`), and a constant `command` (for example `{term: command, value: [0.0, 0.0, 0.0]}`, a velocity command of zero meaning "stand still"). Terms can carry a history of past steps (`history: {steps: 5}`, [how it is laid out](docs/how-it-works.md#a-history-of-past-steps)). If yours needs something else (a height scan), [open an issue](.github/ISSUE_TEMPLATE/new_robot_support.md). The `command` and `base_lin_vel` terms have been checked against one third-party policy (above).
- **Joint order matters.** `inspect` lists joints in the model's order, which may not be your policy's output order, and a wrong order runs without any error. So the starter file says `confirmed_order: false` and fallcheck refuses to run until you check the order and set it to `true`.
- **Sizes are checked.** For example: `Size mismatch: the policy expects 45 inputs, but your observation layout builds 42: base_ang_vel(3) + projected_gravity(3) + joint_pos(12) + joint_vel(12) + last_action(12) = 42`.

To ask "is policy A better than policy B?", run both on the same conditions and use `compare` (add `--by-condition` to see where). See [docs/comparing-policies.md](docs/comparing-policies.md).

To share a result, check it and strip your file paths with `fallcheck record runs.jsonl --share out.jsonl`. What a shared record contains, and the consent note it needs: [docs/record-format.md](docs/record-format.md).

### On every new version, automatically

Add one file to your repository and GitHub tests each new policy against the last one, on the same conditions. If the new one falls more, the check turns red:

```yaml
# .github/workflows/fallcheck.yml
name: fallcheck
on: pull_request
permissions: {contents: read}
jobs:
  fallcheck:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: Davuddevelop/fallcheck@master
        with:
          model: robot/scene.xml
          policy: policies/walk.onnx
          obs: obs.yaml
```

It runs on GitHub's machines or your own, and sends nothing anywhere else. How it decides, and what it can miss: [docs/github-check.md](docs/github-check.md). The same check by hand: `fallcheck gate --model … --policy new.onnx --baseline old.onnx --obs obs.yaml`.

## How it works

1. You describe the setup in a YAML file: what the policy sees, how its output becomes joint targets, the control rate, and the *test box*.
2. fallcheck draws N cases from the box. Every condition is sampled uniformly and independently:

   | condition | unit | default range |
   |---|---|---|
   | push to the torso | N·s (requested impulse) | 0 to 5 |
   | push direction | degrees | 0 to 360 |
   | push time | s | 0.5 to 1.5 |
   | ground slope | degrees | 0 to 10 |
   | extra payload on the torso | kg | 0 to 2 |
   | floor friction | coefficient | 0.5 to 1.0 |
   | motor weakness | % torque lost | 0 to 15 |

3. Each case runs for 5 s in MuJoCo with your policy in the loop. A **fall** is the torso tilting more than 35 degrees or dropping below a set height for at least 0.3 s.
4. You get the fall rate with a 95% Wilson interval, a breakdown by condition, a GIF of the worst fall, `report.html`, `report.md`, and `runs.jsonl` with every run's conditions and seeds.

**Requested versus delivered push.** A push is a constant force over 0.05 s, but the simulator decides "is the push on?" once per 20 ms control step, so a 50 ms window covers 2 or 3 steps.
A request of 3.0 N·s (60 N) is really 2.4 N·s if the push starts at 0.505 s (2 steps on) or 3.6 N·s if it starts at 0.495 s (3 steps on).
fallcheck records both numbers for every run and groups its tables by the requested one. More in [docs/how-it-works.md](docs/how-it-works.md).

**Reproducible.** Sampling, the simulator and the policy each have their own seed, because one global seed hides which part changed a result.
`fallcheck replay` re-runs one case from `runs.jsonl` and checks it matches the stored result exactly (same machine, same MuJoCo version, which is pinned).
`runs.jsonl` records the file paths you used, so look at it before you share it.

## What it does not do

- **It does not prove a robot or a policy is safe.** It measures how often a robot falls inside the box you declare. Zero falls in 300 runs means "probably below about 1%", not "zero" (fallcheck prints this for you).
- **It does not search for rare failures.** Sampling is uniform on purpose, because that is what makes "falls ÷ runs" a fair rate. A failure that happens once in ten thousand cases will usually not show up in 300 runs.
- **A simulator is not the real robot.** Real motors, floors, sensors and wear are not modelled; delay only if you ask for a fixed one (`delay:`, [docs/how-it-works.md](docs/how-it-works.md#delay)).
- The interval covers sampling luck only. It does not cover a wrong model or a wrong fall rule.
- The example policies were trained in the same box they are tested in, and training is luck-sensitive: of three policies trained the same way, two were no better than doing nothing ([docs/example-results.md](docs/example-results.md)).

## Repository map

| | |
|---|---|
| `src/fallcheck/` | the tool (about 3,300 lines): `stats`, `config`, `sampling`, `sim`, `policy`, `runner`, `effects`, `replay`, `report`, `compare`, `compare_page`, `gate`, `importer`, `why`, `memory`, `inspect_model`, `record`, `cli` |
| `examples/` | the example quadruped, a trainer (`train_ppo.py`), a policy exporter (`export_policy.py`), pre-trained policies, `go1/`, `go2/`, `g1/`, `unitree_g1/`, `playground_go1/` |
| `docs/` | `how-it-works.md` (a beginner's lesson), `exporting-your-policy.md`, `comparing-policies.md`, `go1-example.md`, `example-results.md`, `record-format.md` |
| `tests/` | the `pytest` suite |

Roadmap: more observation terms (height scans) and robots; optional noise on observations.

## License

Created by Davud Ali. Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE); the name and logo are covered by [TRADEMARKS.md](TRADEMARKS.md). The example robot and policies were written for this repository. The Unitree Go1 model is not included; it is fetched from MuJoCo Menagerie and keeps its own BSD-3-Clause licence.
This project is not affiliated with Unitree Robotics or Google DeepMind. No telemetry, no accounts, and no network calls from the tool (only `examples/go1/setup.sh` runs `git clone`).
