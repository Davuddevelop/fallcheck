# Comparing two policies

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
Real output for the Go1 policy (A) against doing nothing (B), from the two runs of `python examples/go1/run.py`, some of the rows:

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
(resampling the runs); see [how-it-works.md](how-it-works.md). Comparing in a declared box says nothing about conditions outside it.
