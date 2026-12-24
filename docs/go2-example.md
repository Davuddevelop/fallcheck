# The Unitree Go2 example: walking with a load

```
python examples/go2/run.py          # two policy versions, the same 600 pushes and loads each, then compared
```

The question it answers: **does the newer walking policy fall where the older one did not, with something on the
robot's back?**

The policies and the robot are not part of this repository. `examples/go2/setup.py` downloads them at fixed
versions:

- the older policy, [diasAiMaster/unitree-go2-velocity-flat](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat) (BSD-3-Clause),
- the newer one, [diasAiMaster/unitree-go2-walk-flat-isaaclab](https://huggingface.co/diasAiMaster/unitree-go2-walk-flat-isaaclab) (BSD-3-Clause),
- the Unitree Go2 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause).

The author of the policies has not endorsed this example.

The last step writes `fallcheck_out/go2_compare.html`: both versions by push direction, with replays.

## What differs between the two versions

Their inputs are the same 45 numbers in the same order, but the scales, default stance, action scale and motor
gains differ, so each has its own `obs_*.yaml` and its own copy of the model. The test box is identical in both
files, which is what lets `fallcheck compare` pair them run by run. So the comparison is of each policy **with its
own motor gains**.

## The test box

Walking forwards at 0.5 m/s on flat ground, friction 0.8. A load of 0 to 5 kg added to the trunk's mass, and one
push of 0 to 30 N·s from any direction. A fall is more than 45° of tilt or the trunk below 0.15 m. These numbers
were chosen for this example; they are not a standard, and a fall rate only means something with its box.

## Limits

- The load changes the trunk's weight only. It does not move the centre of mass, as a real mast or arm would.
- The simulator is MuJoCo with the Menagerie model. Neither policy was trained on exactly this model, and the newer
  one was trained in Isaac Lab with a different actuator model. The torque limit here is 23.5 N·m for both.
- Simulation only. It does not show that a robot is safe.
