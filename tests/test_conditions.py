# The test box must really change the physics: floor friction has to win over a robot's own foot friction.
from conftest import MODEL, OBS, conditions
from fallcheck.config import load_config
from fallcheck.sim import Env


def _env_with_foot_friction(tmp_path, foot_friction, priority=""):
    xml = open(MODEL).read().replace('friction="0.4 0.005 0.0001"', f'friction="{foot_friction} 0.005 0.0001"{priority}')
    path = tmp_path / "q.xml"
    path.write_text(xml)
    return Env(str(path), load_config(OBS))


def test_floor_friction_overrides_a_grippier_foot(tmp_path):
    # A foot with friction 0.9 would silently beat a sampled floor value of 0.55 (MuJoCo takes the larger one).
    env = _env_with_foot_friction(tmp_path, 0.9)
    env.reset(conditions(friction=0.55), sim_seed=0)
    m = env.model
    touching = [g for g in range(m.ngeom) if m.geom_contype[g] and g != env.floor]
    assert touching and all(m.geom_friction[g, 0] == 0.55 for g in touching)
    assert m.geom_friction[env.floor, 0] == 0.55


def test_floor_friction_also_wins_when_the_foot_has_higher_priority(tmp_path):
    env = _env_with_foot_friction(tmp_path, 0.9, priority=' priority="1"')
    env.reset(conditions(friction=0.5), sim_seed=0)
    feet = [g for g in range(env.model.ngeom) if env.model.geom_friction[g, 0] == 0.5 and g != env.floor]
    assert len(feet) >= 4


def test_conditions_are_restored_between_runs():
    env = Env(MODEL, load_config(OBS))
    base_mass = env.model.body_mass[env.base]
    env.reset(conditions(payload_kg=2.0, friction=0.5, motor_weakness_pct=15.0), 0)
    assert env.model.body_mass[env.base] == base_mass + 2.0
    env.reset(conditions(payload_kg=0.0, friction=1.0, motor_weakness_pct=0.0), 0)
    assert env.model.body_mass[env.base] == base_mass
