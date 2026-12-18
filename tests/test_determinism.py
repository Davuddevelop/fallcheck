# Same seeds -> same result, bit for bit; and worker count must not change anything.
from conftest import MODEL, OBS, conditions
from fallcheck import check
from fallcheck.config import load_config
from fallcheck.policy import load_policy
from fallcheck.sim import Env, run_episode


def test_same_seeds_same_result():
    cfg = load_config(OBS)
    env, pol = Env(MODEL, cfg), load_policy("examples.policies:zero")
    c = conditions(push_impulse=4.0, push_yaw_deg=40.0, slope_deg=6.0, payload_kg=1.5, motor_weakness_pct=12.0)
    a = run_episode(env, pol, c, sim_seed=11, policy_seed=22)
    b = run_episode(env, pol, c, sim_seed=11, policy_seed=22)
    assert a == b                                   # includes the final-state hash


def test_different_sim_seed_changes_the_state():
    cfg = load_config(OBS)
    env, pol = Env(MODEL, cfg), load_policy("examples.policies:zero")
    a = run_episode(env, pol, conditions(), 1, 0)
    b = run_episode(env, pol, conditions(), 2, 0)
    assert a.final_hash != b.final_hash             # the simulator seed really is used


def test_one_worker_and_two_workers_agree():
    kw = dict(runs=8, out_dir=None, progress=False)
    one = check(MODEL, "examples.policies:zero", OBS, workers=1, **kw)
    two = check(MODEL, "examples.policies:zero", OBS, workers=2, **kw)
    assert one.runs == two.runs
