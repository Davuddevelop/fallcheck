# What the example quadruped teaches, honestly

The numbers behind the README's first example. Every number here was measured by running the tool.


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
- **Training is luck-sensitive.** Three policies were trained the same way for 10 minutes, with different random seeds. On 600 conditions
  that none of the tables here use (sampling seed 1000) they fell 15.2%, 12.0% and 4.0% of the time, against 11.7% for doing nothing.
  Two of the three were no better than doing nothing. The 4.0% one is the one shipped. It was then checked again on two fresh sets of
  600 conditions: 3.8% (seed 0) and 3.3% (seed 2000), against 10.2% and 10.5% for the do-nothing baseline.
  (The choice was made before the floor-friction fix described in [CHANGELOG.md](../CHANGELOG.md); every number here was re-measured after the fix and moved by a few tenths of a point at most.)
  So `python examples/train_ppo.py` will not give a good policy on every seed, or exactly this one: training stops after 10 minutes of wall-clock time, so a faster or slower machine takes a different number of steps.
  This is a reason to check your own policies with a tool like this one, not to trust a single training curve.

The example robot is soft, light and narrow on purpose: a stiffer, wider, heavier version never fell in the default box, which makes a dull demo.

Numbers can differ slightly on another machine, MuJoCo or onnxruntime version. Bit-for-bit replay is promised only on the same machine with the same versions.
