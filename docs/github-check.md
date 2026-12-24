# The GitHub check

Every time someone changes a policy, this tests the new version and the last one
on the same random conditions, and turns red if the new one falls more. The
result is on the check's page: a table, where they differ, and the full report
as a download.

If more than 2% of either version's runs blow up the simulator (NaN or huge values), the check is an **error** (exit code 2), not a pass.

## Set it up

You need a MuJoCo model, a policy file and an `obs.yaml` that already work with
`fallcheck run` on your machine. Then add the file from the
[README](../README.md#on-every-new-version-automatically), change the three
paths, and open a pull request that changes the policy.

| Setting | Default | |
|---|---|---|
| `model`, `policy`, `obs` | | the same three files as `fallcheck run` |
| `baseline` | the same policy file on the base branch | a file to compare with instead, such as the version on your robot |
| `runs` | 600 | for each version |
| `report` | true | keep the report as a download |

- **To make it block a merge,** make the check required in your repository's branch rules.
- **Policies in Git LFS:** add `with: {lfs: true}` to `actions/checkout`.
- **A robot or policy you can't put on GitHub's machines:** use your own runner (`runs-on: self-hosted`). Nothing is sent anywhere else.
- **For a version that never changes under you,** replace `@master` with a commit.

## How it decides

Both versions meet exactly the same conditions. Where both fall, or both stay
up, nothing is learned about which is better. So it counts the conditions where
**only one** of them fell. If the two were equally good, each of those would be
a coin toss.

It turns red when the new version lost so many of those tosses that luck would
rarely do it: an exact sign test, under 1 in 20 counting both directions. Two
equally good versions turn it red at most 1 time in 40.

| Only the new one fell | Only the last one fell | |
|---|---|---|
| 4 | 0 | passes: luck does this 1 time in 8 |
| 6 | 0 | red |
| 12 | 6 | passes |
| 20 | 6 | red |

## What it can miss

- **Small changes.** Green means "no difference found", and the page says how big a difference could still be hiding. More runs find smaller ones.
- **One bad side.** A version can fall less overall and more from one direction. The page lists where the versions differ most, but those are leads, and they never turn it red.
- **Anything outside your test box,** and everything a simulator leaves out. Green does not show that a robot is safe.
- **A changed `obs.yaml`.** Both versions run with today's. If you changed what the policy sees, the last version can't run and the check says so.

The conditions are the same on every run, so the same two files always give the
same answer. That also means that picking policies by this check, over and over,
slowly fits them to these conditions. Now and then, test with other seeds:
`fallcheck run --seed-sampling 1`.
