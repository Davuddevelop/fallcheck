# `fallcheck why`: it walked in training and falls here

```
fallcheck why --model model.xml --policy policy.onnx --obs obs.yaml
```

Nothing pushes the robot. The policy first runs as you configured it, for 5 seconds from 3 slightly different starting
poses. If it falls, or does not move roughly as commanded, fallcheck undoes the usual mistakes **one at a time** and
runs it again. It lists every single change that makes it walk, the smoothest walk first.

## What it tries

- **Joint order:** the model's own, by depth (as Isaac Lab with PhysX lists them), the motors' order, and for robots with
  2 to 4 equal limbs every order of the limbs, both limb by limb and by joint type.
- **Observations:** each term's sign, common scales, any two terms swapped, joint angles not measured from the stance.
- **History** (only when `obs.yaml` has one): each term's steps in the other order, and term by term against step by step.
- **Delay:** sensor readings, or actions, one control step late; or a delay your `obs.yaml` asks for, removed.
- **Actions:** common scales; when each joint has its own, all of them multiplied, or one number for all.
- **Robot and simulator:** motor stiffness and damping, the joints' own damping, dry friction and inertia, the physics step, the
  control rate.

## What the policy remembers

Many policy files carry the average and spread of every input they saw in training. When yours does, `why` compares them
with what it builds, and names the inputs that do not match, for example:

```
Unlike training: the policy file remembers what its inputs looked like, and before anything has moved these do not match:
  projected_gravity: for example input 5 is +1.00 here, and was -1.00 (spread 0.04) in training
```

It looks at the very start, where nothing has moved and only the wiring can be the reason (more than 4 spreads away), and
if all is well there, at the first 0.2 s (more than 6). We broke three public policies, 11 ways each
(`examples/memory_check.py`, in simulation):

| | Go2 | G1 | Go1 |
| --- | --- | --- | --- |
| Named an input the mistake had touched | 6 of 11 | 5 of 11 | 6 of 11 |
| Said nothing | 5 | 6 | 5 |
| Named the wrong input | 0 | 0 | 0 |
| Said something when nothing was wrong | no | no | no |

We set the two limits after looking at the Go2 and part of the G1 results, so only the Go1 column is a fresh test. It does
not notice inputs that are too small, a flipped turning rate, joints in the wrong order, or a wrong action scale. Silence is
not a pass.

### Two networks, one feeding the other

If one network's output goes into another (a planner into a motion tracker), check the joint:

```
fallcheck chain planner.pt tracker.pt --at 64
```

`--at` is the input of the second network where the first one's outputs begin, counting from 0. It feeds the first network 500
random inputs drawn from its own training averages (each input on its own, so only roughly like training) and compares
what comes out with what the second was trained on. A big distance often means a step between them is missing, such as
a clip, a spread and an average. No robot model is needed. Both files must carry their averages.

## What it does not try

Another number of past steps than your `obs.yaml` says (the size would not fit the policy), delays longer than one step or uneven ones, filters, a sensor in another frame, contact details, joints in one order
for the observation and another for the action, or two mistakes at once. It also cannot tell you that the policy itself
is bad. When no single change helps, it says so.

## How far to trust it

A change that makes the robot walk is a strong hint, not proof of the cause. Halving the control rate can hide a gain
that is too high. That is why every change that works is listed, and why you should check it against your training config.

We broke two public Go2 walking policies on purpose, 13 ways each (`examples/go2/break_it.py`, in simulation):

| | of 26 |
| --- | --- |
| The mistake stopped it walking as commanded | 20 |
| ... and the right kind of change was in the list | 20 of 20 |
| ... and was first in the list | 19 of 20 |
| **The robot walked anyway, so the mistake was not noticed** | **6** |

Read that table with care. We chose the mistakes, they are all of kinds the tool tries, there was one at a time, and it is
one robot. "Right kind" means, for example, motor damping when we had changed the motor damping, not always the exact
number. It says the method works on the mistakes it knows. It does not say how often it will find yours.

The 6 it missed are the reason a pass here is not proof that the wiring is right.

## Something else that does this

[gaitkeeper](https://github.com/dundysm/gaitkeeper) looks at the same question another way: with a recording from the
training simulator it compares the two step by step, which can show a cause where this can only suggest one. If you can
make that recording, use it.
