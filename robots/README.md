# Robot cards

One folder per robot. A card says which robot, which files describe it, what has been checked, and what has not.
A card is not a safety statement: it only says the observation layout was written down and (where stated) checked.

Each folder has a `card.yaml` with these keys:

- `name`, `kind` (quadruped, biped, ...), `simulator: mujoco`
- `model`: where the MJCF comes from and its licence
- `obs`: list of observation files in this repo (paths relative to the repo root)
- `policy`: where a policy comes from, or `none`
- `checked`: what a person actually verified, in plain words
- `not_checked`: what has not been verified
- `contributed_by`: a GitHub name

To add a robot: copy a folder, fill it in, run `pytest tests/test_robot_cards.py`. Every file a card names must exist and every obs file must load.

Robots wanted (open an issue first): other quadrupeds in MuJoCo Menagerie, small hobby quadrupeds and bipeds with an ONNX policy, any policy whose author is happy to be listed.
