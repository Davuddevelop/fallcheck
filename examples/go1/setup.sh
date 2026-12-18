#!/usr/bin/env bash
# Downloads the Unitree Go1 model from MuJoCo Menagerie into examples/go1/menagerie/ (git-ignored).
# The model files are NOT part of this repository; they are fetched from their own repository, at a fixed commit.
#   Menagerie:  https://github.com/google-deepmind/mujoco_menagerie   (Google DeepMind)
#   Go1 model:  unitree_go1/, BSD-3-Clause, copyright Unitree Robotics (see unitree_go1/LICENSE after download)
# Run from anywhere:  bash examples/go1/setup.sh
set -euo pipefail
cd "$(dirname "$0")"

COMMIT=c78175e250ba36b0c131b8886bdce64eb77bb22a      # the Menagerie commit this example was tested with

if [ ! -d menagerie/.git ]; then
  # Partial + sparse clone: only the Go1 folder (and the top-level files) are downloaded, not all of Menagerie.
  git clone --quiet --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie menagerie
  git -C menagerie sparse-checkout set unitree_go1
fi
git -C menagerie checkout --quiet "$COMMIT"

echo "Go1 model ready: $(pwd)/menagerie/unitree_go1/scene.xml"
echo "Licence: $(pwd)/menagerie/unitree_go1/LICENSE (BSD-3-Clause, Unitree Robotics)"
