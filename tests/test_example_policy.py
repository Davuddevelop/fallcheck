# The pre-trained example policy shipped in examples/ must load and match the example observation layout.
import os

from conftest import MODEL, OBS, ROOT
from fallcheck import check
from fallcheck.config import load_config
from fallcheck.policy import check_policy_sizes, load_policy

POLICY = os.path.join(ROOT, "examples", "policy.onnx")


def test_shipped_policy_matches_layout():
    cfg = load_config(OBS)
    pol = load_policy(POLICY)
    assert (pol.in_dim, pol.out_dim) == (42, 12)
    check_policy_sizes(pol, cfg)


def test_shipped_policy_runs_a_few_episodes():
    res = check(MODEL, POLICY, OBS, runs=4, out_dir=None, workers=1, progress=False)
    assert res.n == 4
