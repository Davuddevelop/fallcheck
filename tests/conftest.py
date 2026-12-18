# Shared test setup: paths to the example robot and a helper that makes a Conditions object.
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "examples", "quadruped.xml")
OBS = os.path.join(ROOT, "examples", "obs.yaml")


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)      # so `examples.policies:zero` can be imported


def conditions(**kw):
    from fallcheck.sampling import Conditions
    base = dict(push_impulse=0.0, push_yaw_deg=0.0, push_time=1.0, slope_deg=0.0,
                payload_kg=0.0, friction=0.8, motor_weakness_pct=0.0)
    base.update(kw)
    return Conditions(**base)
