# Contributing

Thanks for helping. fallcheck is intentionally small: a beginner should be able to read every file and explain it.
That is the main rule for contributions.

## Ground rules

- **Keep it small and plain.** Prefer clear, commented code over clever code. Each file starts with a comment saying what it is for.
- **Never claim more than the tool does.** fallcheck measures how often a robot falls under a declared box, in simulation. Do not write "safe", "verified", "validated", "certified" or "compliant" about a robot or policy anywhere (code, docs, issues).
- **Uniform sampling only.** Version 0.1 does not search for failures; that is what keeps the fall rate an honest estimate. Search belongs in a different tool.
- **No network calls, no telemetry, no accounts.**
- **Every number in the docs comes from a real run.** Never invent results.

## Setting up

```
git clone https://github.com/Davuddevelop/fallcheck
cd fallcheck
pip install -e ".[dev]"
pytest
```

Rendering the replay GIF needs OpenGL. On headless Linux: `sudo apt install libegl1 libgl1-mesa-dri` (fallcheck sets `MUJOCO_GL=egl` for you).

## Pull requests

1. Open an issue first for anything bigger than a small fix.
2. Add or update a test. Run `pytest`.
3. Keep the diff small. Explain *why* in the description.
4. Sign off your commits with `git commit -s`. That adds a `Signed-off-by` line, which means you agree to the
   [Developer Certificate of Origin](https://developercertificate.org/): you wrote the change, or have the right to submit it
   under this project's licence. You keep your copyright. If an AI tool wrote a large part of it, say so in the pull request.

## Adding support for a new robot

Open a "new robot support" issue and include the MJCF (or a link and its licence), the joint names, and the observation layout your policy was trained with. Robot-specific files go in `examples/`, never in the core package.

A robot card (`robots/<name>/card.yaml`, see `robots/README.md`) is the lightest way to contribute: it records which files describe a robot and what has and has not been checked. `pytest tests/test_robot_cards.py` must pass.
