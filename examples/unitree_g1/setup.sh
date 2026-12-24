#!/usr/bin/env bash
# Unitree's own G1 (29 joints) walking policy, which sees the last 5 steps of every term. Downloads into
# examples/unitree_g1/third_party/ (git-ignored); none of it is part of this repository.
#   policy and deploy.yaml:  https://github.com/unitreerobotics/unitree_rl_lab   (Apache-2.0, see its LICENCE)
#   robot model:             https://github.com/unitreerobotics/unitree_mujoco   (BSD-3-Clause, see its LICENSE)
# Run from anywhere:  bash examples/unitree_g1/setup.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party && cd third_party

fetch() {                                   # one folder (and the top-level files) of one commit
  local name=$1 commit=$2 folder=$3
  if [ ! -d "$name/.git" ]; then
    git clone --quiet --filter=blob:none --no-checkout "https://github.com/unitreerobotics/$name" "$name"
    git -C "$name" sparse-checkout set "$folder"
  fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$name" checkout --quiet "$commit"
}
fetch unitree_rl_lab 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3 deploy/robots/g1_29dof/config/policy/velocity/v0
fetch unitree_mujoco 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d unitree_robots/g1

P=examples/unitree_g1/third_party/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0
M=examples/unitree_g1/third_party/unitree_mujoco/unitree_robots/g1/g1_29dof.xml
O=examples/unitree_g1/third_party/imported
cat <<TEXT
Ready. From the repository folder:
  fallcheck import $P/params/deploy.yaml --model $M --policy $P/exported/policy.onnx --out $O
  fallcheck run --model $O/model.xml --policy $P/exported/policy.onnx --obs $O/obs.yaml
TEXT
