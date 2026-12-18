# Draws test conditions uniformly from the box, and derives separate seeds for each run.
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import CONDITIONS, Config

# Three independent random streams. Keeping them apart means that changing, say, the
# policy noise never changes which conditions get sampled.
STREAM_SAMPLING, STREAM_SIM, STREAM_POLICY = 0, 1, 2


@dataclass
class Conditions:
    push_impulse: float        # N*s requested
    push_yaw_deg: float
    push_time: float           # s
    slope_deg: float
    payload_kg: float
    friction: float
    motor_weakness_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def derive_seed(base_seed: int, stream: int, run: int) -> int:
    """A reproducible 32-bit seed for (base seed, which stream, which run)."""
    return int(np.random.SeedSequence([base_seed, stream, run]).generate_state(1)[0])


def sample_conditions(cfg: Config, seed: int) -> Conditions:
    """Uniform random conditions inside the box. No searching, no importance weighting:
    that is what makes 'falls / runs' an honest estimate of the fall rate inside the box."""
    rng = np.random.default_rng(seed)
    return Conditions(**{name: float(rng.uniform(*cfg.box[name])) for name in CONDITIONS})
