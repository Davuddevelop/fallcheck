# fallcheck: measure how often a MuJoCo robot policy falls, with an honest interval.
import os
import sys

# On a headless Linux machine (no screen) MuJoCo must render offscreen with EGL.
# This has to be set BEFORE mujoco is imported anywhere.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

__version__ = "0.1.0"

from .runner import check  # noqa: E402,F401  (public API: from fallcheck import check)
