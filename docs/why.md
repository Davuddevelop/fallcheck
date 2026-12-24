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
- **Actions:** common scales.
- **Robot and simulator:** motor stiffness and damping, the joints' own damping, dry friction and inertia, the physics step, the
  control rate.

## What it does not try

Past steps stacked in the observation, delays, filters, a sensor in another frame, contact details, joints in one order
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
