# The Unitree Go1 example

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

![A Go1 being pushed and falling over](go1_worst_fall.gif)

*The fastest fall of the seed-0 run: run 70, 0.76 s in, a 16.56 N·s push requested (19.88 delivered) at 0.54 s, a 10.7 degree slope, 1.57 kg payload, friction 0.76, motors 16.1% weaker.*

Caveats: the policy was trained in the same box it is tested in, a 12-minute PPO run is not a tuned locomotion policy (it only has to stand), and this example says nothing about other robots (for a Go2, see [go2-example.md](go2-example.md)).
