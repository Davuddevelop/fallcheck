# A condition that changes nothing in the simulation must be said out loud, never reported as tested.
import json

from conftest import MODEL, OBS
from fallcheck import check
from fallcheck.config import load_config
from fallcheck.effects import condition_effects
from fallcheck.policy import load_policy
from fallcheck.report import checked_text, summarize
from fallcheck.runner import read_runs
from fallcheck.sim import Env


def test_every_condition_of_the_example_changes_the_simulation():
    cfg = load_config(OBS)
    found = condition_effects(Env(MODEL, cfg), load_policy("examples.policies:zero"), cfg)
    assert set(found) >= {"push_impulse", "push_yaw_deg", "push_time", "slope_deg", "payload_kg", "friction"}
    assert all(found.values()), found


def test_a_setting_that_does_nothing_is_caught_and_left_out(tmp_path, monkeypatch, capsys):
    """Break friction on purpose, the way it once broke by accident."""
    real = Env._apply_conditions

    def deaf_to_friction(self, c):
        import dataclasses
        real(self, dataclasses.replace(c, friction=0.8))

    monkeypatch.setattr(Env, "_apply_conditions", deaf_to_friction)
    res = check(MODEL, "examples.policies:zero", OBS, runs=12, out_dir=str(tmp_path), workers=1, render=False, progress=False)
    assert res.meta["condition_effects"]["friction"] is False
    assert "friction had NO EFFECT" in capsys.readouterr().err
    meta, rows = read_runs(str(tmp_path / "runs.jsonl"))
    assert summarize(meta, rows)["breakdown"]["friction"] == []
    for name in ("report.html", "report.md"):
        assert "NOT TESTED: floor friction had no effect" in (tmp_path / name).read_text(encoding="utf-8")


def test_an_older_runs_file_claims_nothing():
    assert checked_text({}) == ""
    assert checked_text({"condition_effects": {"friction": True}}).startswith("Checked before the runs: floor friction")


def test_a_friction_only_contacts_list_is_covered(tmp_path):
    """Contacts listed as <pair> keep their own friction unless fallcheck sets it too: the check agrees it does."""
    path = tmp_path / "pairs.xml"
    path.write_text(open(MODEL).read().replace(
        "</mujoco>", '<contact><pair geom1="floor" geom2="FL_foot" friction="0.6 0.6 0.005 0.0001 0.0001"/></contact></mujoco>'))
    cfg = load_config(OBS)
    assert condition_effects(Env(str(path), cfg), load_policy("examples.policies:zero"), cfg)["friction"]
