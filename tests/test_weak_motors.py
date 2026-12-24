# Weak motors must also lower a torque limit that a model writes on the joint, not on the motor.
import numpy as np

from conftest import OBS, MODEL, conditions
from fallcheck.config import load_config
from fallcheck.sim import Env


def test_a_torque_limit_on_the_joint_is_weakened_too(tmp_path):
    env = Env(MODEL, load_config(OBS))
    env.model.jnt_actfrclimited[1:] = 1
    env.model.jnt_actfrcrange[1:] = [-10.0, 10.0]
    env._orig["jnt_actfrcrange"] = env.model.jnt_actfrcrange.copy()
    env.reset(conditions(motor_weakness_pct=20.0), 0)
    assert np.allclose(env.model.jnt_actfrcrange[1:], [-8.0, 8.0])
    env.reset(conditions(), 0)
    assert np.allclose(env.model.jnt_actfrcrange[1:], [-10.0, 10.0])        # and it comes back
