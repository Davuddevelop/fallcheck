# How fallcheck works

This file is written to teach. If you read it top to bottom you should be able to explain every part of the tool
to someone else. Each section ends with a **Check yourself** question; try to answer it before reading on.

The code is small on purpose. Each idea is followed by a pointer to the file where it lives.

---

## 1. What is a policy?

A **policy** is a function: it takes in what the robot can sense right now and returns what the robot should do next.

```
action = policy(observation)
```

In reinforcement learning (RL) the function is a small neural network. Training adjusts its numbers (weights)
so that, over many simulated trials, the robot earns more reward (for example: stay upright).

Why is this hard to test? A normal function like `add(2, 3)` can be unit-tested, because you can list the cases that
matter. A neural network has no such list. It can behave perfectly on every situation you tried and still do
something silly on one you did not. **fallcheck tries many situations you did not hand-pick** and counts how often
the robot ends up on the floor.

> **Check yourself:** why can't you prove a neural network is correct by trying it ten times?

## 2. What is an observation?

The **observation** is the list of numbers the policy gets. For the example robot it is 42 numbers:

| term | numbers | meaning |
|---|---|---|
| `base_ang_vel` | 3 | how fast the body is rotating (like a gyroscope) |
| `projected_gravity` | 3 | which way "down" is, from the body's point of view (like the tilt part of an IMU) |
| `joint_pos` | 12 | each joint angle, minus its default (standing) angle |
| `joint_vel` | 12 | how fast each joint is turning |
| `last_action` | 12 | what the policy output one step ago |

3 + 3 + 12 + 12 + 12 = 42. Each term is multiplied by a **scale** so the numbers are of similar size (neural networks
train better that way).

**The order and the scales are part of the policy.** If training used `[joint_pos, joint_vel, ...]` and the
checker builds `[joint_vel, joint_pos, ...]`, the network still happily returns numbers. They are just garbage, and
nothing crashes. This is one of the most common silent bugs in robot learning, so fallcheck makes you write the layout
down in `obs.yaml`, checks the sizes, and refuses to run when they do not match
(`policy.py: check_policy_sizes`, `config.py`).

### The walking clock

Some policies are also given the time within a step cycle. There are two forms, and the key you write picks one:

- `{term: gait_phase, freq_hz: 1.4}`: **4 numbers**, cos and sin of two legs' clocks, half a cycle apart.
- `{term: gait_phase, period: 0.6}`: **2 numbers**, sin and cos of one clock with a cycle of 0.6 s, as mjlab and
  Unitree's `unitree_rl_mjlab` build it. Both are zero when the command says to stand.

### A history of past steps

Some policies see not only the newest value of a term but its last few values. Say so on a term, or for all of them:

```yaml
observation:
  - {term: joint_pos, scale: 1.0, history: 5}    # this term only

history: {steps: 5}                              # every term that does not say otherwise
```

The observation is then built **term by term, each term's steps oldest first**: five gyroscope readings, then five
gravity directions, and so on. Before anything has happened, the history is filled with the first observation. This is
how Isaac Lab and Unitree's `unitree_rl_lab` controller build it. Two settings change the layout, if your code differs:

- `history: {steps: 5, newest_first: true}`: each term's steps newest first.
- `history: {steps: 5, by_frame: true}`: all terms of one step together, then all terms of the next (every term then
  needs the same number of steps).

A wrong order has the right size, so nothing crashes. `fallcheck why` tries both switches.

> **Check yourself:** the policy wants 45 numbers but your layout builds 42. Where does fallcheck stop, and what does it tell you?

## 3. What is an action?

The policy outputs one number per joint. fallcheck turns each into a **target angle**:

```
target = default_angle + scale * action
```

`scale` is usually one number. Some training setups give every joint its own (mjlab does); then write one per joint,
by name or as a list in the order of `action.joints`:

```yaml
action:
  scale: {left_hip_pitch_joint: 0.55, left_hip_roll_joint: 0.35, ...}   # every joint in `joints`
```

A small controller inside each motor (a **PD controller**) pulls the joint toward the target like a spring with damping:
`torque = kp * (target - angle) - kv * velocity`. With `scale = 0.25`, an action of 1.0 means "aim a quarter of a
radian (about 14 degrees) away from the default pose".

An action of exactly zero means "stay in the default stance". Because the default stance is stable, the robot stands
even with a policy that does nothing. That is a useful baseline: `examples/policies.py:zero`.

## 4. Two clocks: control steps and physics steps

The policy does not act every physics tick:

- **Physics** advances in tiny steps of 2 ms (500 per second). This is the `timestep` in the model file.
- The **policy** acts every 20 ms (50 times per second, "50 Hz"). Each control step runs 10 physics steps.

During one control step the policy's target is held constant. This is how real robots work too (the policy runs on a
computer at a fixed rate, motors run faster). Code: `sim.py: Env.step`.

### Delay

A real robot's sensor readings arrive late, and its motors follow late. None of this is simulated unless you ask:

```yaml
delay: {observation_steps: 1, action_steps: 1}   # whole control steps: 1 step = 20 ms at 50 Hz
```

- `observation_steps`: the velocities, gravity direction and joint readings are that many steps old. The policy's own
  last action, the command and the walking clock are not measured, so they stay current. With a history, each past step
  is what the policy saw then.
- `action_steps`: the motors get each action that many steps late. Until the first one arrives they hold the default
  stance. `last_action` is still what the policy just said.

The delay is the same at every step and in every run. Real delays vary and can be a fraction of a step; that is not
modelled. To see what a delay does to your policy, run it with and without and use `fallcheck compare` on the two.

> **Check yourself:** 100 Hz control with a 2 ms physics step: how many physics steps per control step?

## 5. Impulse and momentum (the physics you need)

A push is a force acting for some time. What matters for how much the robot is "kicked" is not the force alone,
but force times time. That is the **impulse**:

```
impulse J = force F x time t          (units: newton-seconds, N*s)
```

Newton's second law, rewritten, says impulse changes **momentum** (mass times velocity):

```
J = m * (change in velocity)          so         change in velocity = J / m
```

For the example robot, `m` is about 4.3 kg. A push of 3 N*s changes its speed by `3 / 4.3 = 0.7 m/s`, about a
brisk walk. The biggest push in the default box, 5 N*s, is about `1.2 m/s`.

Why use impulse, and not force? A 100 N push lasting 1 ms and a 2 N push lasting 50 ms are both 0.1 N*s and kick the robot
equally hard, for short pushes. Impulse is the number that compares pushes fairly.

### Requested versus delivered impulse (the most important honesty detail)

fallcheck applies a push as a constant force over a short **window** (default 0.05 s), so

```
force = requested impulse / window          e.g.  3 N*s / 0.05 s = 60 N
```

But the simulator only decides "is the push on?" **once per control step**, at the moment the step begins, and then
holds that decision for the whole 20 ms step. The 50 ms window does not divide evenly into 20 ms steps
(50 / 20 = 2.5), so depending on when the push starts it covers either 2 or 3 step-starts:

```
push starts at 0.495 s  ->  window [0.495, 0.545)  contains step starts 0.50, 0.52, 0.54  -> 3 steps
        delivered = 3 steps x 0.02 s x 60 N = 3.6 N*s        (120% of the 3.0 requested)

push starts at 0.505 s  ->  window [0.505, 0.555)  contains step starts 0.52, 0.54         -> 2 steps
        delivered = 2 steps x 0.02 s x 60 N = 2.4 N*s        (80% of the 3.0 requested)
```

So a "3 N*s push" is really anywhere between 2.4 and 3.6 N*s. Nothing is wrong with the simulator: that is just what
happens when a force is applied in discrete steps. But if the tool only printed the requested number, every plot of
"fall rate versus push" would be slightly smeared, and you would never know why.

So fallcheck:

1. records both numbers for every run (`requested_impulse`, `delivered_impulse` in `runs.jsonl`),
2. draws both on the replay GIF,
3. reports the range of delivered / requested in the report.

The per-condition tables group runs by the **requested** value, because that is the number you control. Tests for this are in
`tests/test_push.py`. Code: `sim.py: Env.step`.

To make the two numbers equal, choose a window that is a whole number of control steps (`push: {window_s: 0.04}` at
50 Hz). `run` and `gate` print a note when it is not, and `inspect --write` starts you with one that is.

> **Check yourself:** with a 20 ms control step, what window length would make delivered equal requested for every start time?
> (Hint: the window would have to be a whole number of control steps. Which?)

## 6. The test box, and why sampling is uniform

The **test box** is the set of conditions you declare you care about: pushes up to 5 N*s from any direction at any time
between 0.5 and 1.5 s, slopes up to 10 degrees, up to 2 kg extra on the torso, floor friction 0.5 to 1.0, and motors
that lost up to 15% of their torque. Each condition is drawn **uniformly** in its range: every value is equally likely,
and the seven draws are independent. Code: `sampling.py`.

Why not hunt for the worst case, for example with an optimizer that looks for the push that makes the robot fall?
Because then "29 falls in 300 runs" would no longer mean "about 10% of the box falls". The runs would be the ones that were
**chosen** to fall. The fall rate is a *measurement over a population*, and a measurement needs an unbiased sample of that
population. Searching for failures is a different, useful job (finding the weakest spot), but it answers a different
question. Version 0.1 only measures.

The box is written in the YAML file, so it is **your** claim about what the robot should handle. The result is only ever
a statement about that box.

> **Check yourself:** if you widen the push range from 5 to 10 N*s, should the fall rate go up, down or stay the same? Why can't you compare it to the old number without saying so?

## 7. Why there is an interval: how sure can 300 runs make you?

Suppose 30 of 300 runs fell. The rate you saw is 10%. Is the *true* rate (what you would see with a million runs) exactly 10%?
No. Run again with different seeds and you might see 26 or 35 falls. The more runs, the less it wobbles.

A **confidence interval** puts a number on the wobble. fallcheck uses the **Wilson score interval** (about 10 lines in `stats.py`).
For 29 out of 300 it is about 6.8% to 13.5%: "rates in this range would not have made the observed result surprising".

Why Wilson and not the simple textbook formula `p +/- 1.96 * sqrt(p(1-p)/n)`?
With zero falls the simple formula gives `0 +/- 0`, i.e. "certainly never falls", from only 300 tries. That is nonsense.
Wilson gives about 0% to 1.3% for 0 falls in 300: "none were seen, but the true rate could well be around 1%".

The quick version of the same idea is the **rule of three**: if you saw 0 events in `n` tries, the true rate is probably
below about `3 / n`. For n = 300 that is 1%. When there are zero falls, fallcheck prints exactly that:

> 0 falls in 300 runs: the true rate is probably below about 1.0%, not zero.

Two warnings. First, the per-condition tables use bins of only ~75 runs, so their intervals are wide: do not read too much
into a bar that is a few percent higher than its neighbour. Second, the interval covers *sampling luck only*. It does not cover
"the simulator is wrong" or "the real robot is different".

> **Check yourself:** you want to be able to say "below 0.3%" after zero falls. Using 3/n, how many runs do you need?

## 8. What counts as a fall

Defaults (change them in `obs.yaml`):

- the torso tilts more than **35 degrees** away from the ground's "up" direction, **or**
- the torso drops below a **minimum height** (robot-specific: 0.12 m for the example),
- **and** this lasts at least **0.3 s** (the *grace period*).

The grace period avoids counting a robot that wobbles for a moment and recovers. The tilt is measured against the
ground normal, so a robot standing happily on a 10 degree slope is not "tilted". The reported fall time is when the
fall began, not when the grace period ended. Code: `sim.py: Env.is_down` and `run_episode`.

## 9. Seeds: three separate dice

Randomness shows up in three places, and fallcheck gives each its own **seed** (a number that fixes the random sequence):

1. **sampling seed**: which conditions are drawn,
2. **simulator seed**: small random initial joint offsets,
3. **policy seed**: noise added to the policy's actions (off by default).

If you used one global seed and two runs differed, you could not tell which part caused it. With three, you can change one
and hold the others fixed. Each run gets its own derived seeds (`sampling.py: derive_seed`), and they are all written to
`runs.jsonl`.

`fallcheck replay runs.jsonl --run 42` reads the stored conditions and seeds and re-runs that single case. It then compares
the result, including a fingerprint (hash) of the final robot state, with what was stored. "Bit for bit" is promised on the
same machine with the same MuJoCo version; that is why MuJoCo is pinned to an exact version, and why every report prints the
versions.

## 10. Comparing two policies (`fallcheck compare`)

You trained policy B and then a new policy A. A fell 12 times in 300 runs and B fell 30 times. Is A really better, or did it just get easier conditions?
To remove that luck, run both on **identical conditions** (same sampling seed and box). Now every run is a pair, and there are four kinds:

| | B stood | B fell |
|---|---|---|
| **A stood** | neither | only B |
| **A fell** | only A | both |

Runs where both stood, or both fell, say nothing about which policy is better; they are the same for the two. Only the "only A" and "only B" runs matter.
The difference in fall rates is `(only A - only B) / n`. With 0 "only A" and 17 "only B" in 300 runs, that is `-17 / 300 = -5.7` percentage points.

How wobbly is that number? Use the **bootstrap**: treat the 300 pairs as if they were the whole world, draw 300 pairs with replacement, recompute the difference,
and repeat 10,000 times. The middle 95% of those differences is the interval. If it does not include zero, these runs show a difference in this box. If it does,
they cannot tell the policies apart. The code is 10 lines in `stats.py: paired_difference`. `fallcheck compare` refuses to run if the two files were made with
different conditions, because then the pairing would be meaningless.

> **Check yourself:** A and B both fell in the same 20 runs and nowhere else. What is the difference, and what does that tell you about A versus B?

## 11. What fallcheck cannot tell you

- It **measures** falls inside the box you declared. It does **not prove** a robot or policy is safe, and it never uses
  words like "safe" or "verified".
- It does **not search** for rare failures. A failure that happens 1 time in 10,000 will usually be missed by 300 runs
  (and by the interval, which is about luck, not about unseen corners).
- It is **simulation**. Real motors, real floors, sensor noise, delays (other than a fixed one you ask for) and wear are not in here.
- A fall is defined by *your* rule (tilt, height, grace). A different rule, a different answer.
- "Floor friction" sets the sliding friction of every part of the robot that can touch the floor (feet, but also shins) to the sampled value.
  MuJoCo would otherwise use the larger of the two contacting surfaces' values, or the higher-priority one's, and a grippy foot would hide the condition.

## Where to read the code, in order

1. `stats.py`: the Wilson interval (20 lines).
2. `config.py`: the YAML layout and its checks.
3. `sampling.py`: uniform conditions and seeds.
4. `sim.py`: one robot, one episode, the push, the fall rule.
5. `policy.py`: loading ONNX / TorchScript / Python policies.
6. `runner.py`: many episodes in parallel, `runs.jsonl`.
7. `replay.py`, `report.py`, `compare.py`, `cli.py`: replay, reports, paired comparison, command line.
