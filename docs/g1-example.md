# The Unitree G1 example: a humanoid, walking

```
python examples/g1/run.py          # fetches the policy and the robot, then 600 pushes
```

The policy and the robot are not part of this repository. `examples/g1/setup.py`
downloads them at fixed versions and builds the model:

- the walking policy of [anatolicvs/g1-dex3-walking-policy](https://huggingface.co/anatolicvs/g1-dex3-walking-policy) (Apache-2.0),
- the two files of [their code](https://github.com/anatolicvs/intelligentmachinevision) that build the robot model (Apache-2.0),
- the Unitree G1 with hands from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause).

It runs their model-building code on your machine. Read `setup.py` first if that
matters to you. The authors have not endorsed this example.

## What it needs that a simpler robot does not

See [`examples/g1/obs.yaml`](../examples/g1/obs.yaml):

- `gait_phase`: the walking clock the policy reads.
- `joint_pos` and `joint_vel` with `joints:`: the arms, which it reads but does not drive.
- `keyframe`: holds the arms and fingers in their default pose.
- `push.body` and `fall.body`: the torso, not the pelvis.

## How it was checked against the authors' own code

Same policy, same machine:

- Run side by side with no push for 350 steps, observations start identical and
  joint angles stay within 0.001 radians of each other for the first second (small
  differences then grow, as they do in any contact simulation).
- At the pushes their `push_test.py --setup force` reports the robot surviving,
  less 50 N, fallcheck's robot stayed up in 59 of 60 cases; at those pushes plus
  75 N it fell in 60 of 60. Their push is 0.05 s long and fallcheck's 0.04 s,
  with the same impulse.

## Limits

- The arms are held still. The authors' training and evaluation move them.
- No slopes, payload or weak motors in this box; add them to `obs.yaml`.
- The box is a choice made for this example. A fall rate only means something with its box.
- Simulation only. It does not show that a robot is safe.
