# The record format (version 1)

A **record** is one `runs.jsonl` made by `fallcheck run`, plus a robot card and a short consent note. This page says what is in it, what a record may be used for, and what it may not.

## What a record is for

Two people running the same box on the same robot should get comparable numbers, and anyone should be able to re-run one case and get the same result. That is all. A record is a measurement in simulation inside a declared test box. It is not a statement that a robot or policy is safe, and no number in it is a failure rate outside that box.

## The file

JSON Lines. The first line is `meta`, every other line is one `run`.

**meta** (all required unless marked)

| key | meaning |
| --- | --- |
| `type` | always `"meta"` |
| `record_format` | `1`. Files from before this field existed are read as 1 |
| `fallcheck`, `mujoco`, `onnxruntime`, `numpy`, `python`, `platform` | versions the run used. Bit-for-bit replay can differ across these, so they are kept |
| `config`, `config_hash` | the resolved settings, including the **test box**, and a hash of them |
| `model`, `model_hash` | the robot file; the hash is what is compared, the path is only a label |
| `policy`, `policy_hash` | the policy file, same rule |
| `obs` | the observation layout file |
| `runs` | how many `run` lines follow |
| `base_seeds` | `{sampling, sim, policy}`, three separate seeds |

**run**

| key | meaning |
| --- | --- |
| `run` | 0 to N-1, no gaps |
| `conditions` | the seven sampled values (push impulse, yaw, time, slope, payload, friction, motor weakness). The push impulse is the *requested* value; the delivered one is `delivered_impulse` |
| `seeds` | the three seeds for this run, derived from `base_seeds` |
| `fell`, `fall_time`, `max_tilt_deg`, `steps`, `final_hash` | the outcome. `final_hash` is what `fallcheck replay` compares |

## What the checker proves, and what it does not

`fallcheck record runs.jsonl` re-draws every run's conditions from the seeds and the declared box and compares. It proves the file was sampled uniformly from that box and not edited afterwards. It does **not** prove the simulation was run honestly (only `fallcheck replay` on a machine with the files can), and it cannot say the observation layout matches the policy's training. That is what the robot card's `checked` and `not_checked` lines are for.

Only a file that passes can be quoted as a rate. Directed-search failures, if any are ever contributed, are examples and never rates.

## Before you share one

```
fallcheck record runs.jsonl --share runs_share.jsonl
```

This removes local paths (they can contain your name) and changes nothing else. Open the copy and read it. It still contains your model and policy **file names** and their hashes, the box, and every outcome. If the policy is not yours to share, do not share the record.

## Consent

A record is published only with its author's written yes. Copy this into the issue or pull request that carries the file:

```
Robot card: robots/<name>
I am the author, or I have the author's permission, to share this record.
May be published:   [ ] the fall rate and interval   [ ] charts   [ ] the file itself   [ ] nothing public, test only
Name to show:       [ ] my GitHub name   [ ] anonymous
I understand this is a measurement in simulation inside the stated box, not a safety statement.
I can withdraw this record at any time by opening an issue; it will be removed from the public list.
```

Nothing is public until at least the first box is ticked. Withdrawal removes the record from what we publish; it cannot recall copies others already made, so tick "the file itself" only if that is fine.

## Compatibility

`record_format` changes only when a field is removed or its meaning changes. Adding a field does not change it. The checker refuses a format it does not know instead of guessing.
