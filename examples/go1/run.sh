#!/usr/bin/env bash
# Runs fallcheck on the Unitree Go1 (fetched by setup.sh) in the WIDER test box, for the shipped policy and for the
# do-nothing baseline, then compares the two on identical conditions. Needs: pip install -e . (from the repo root).
set -euo pipefail
cd "$(dirname "$0")/../.."
bash examples/go1/setup.sh
MODEL=examples/go1/menagerie/unitree_go1/scene.xml
fallcheck run --model $MODEL --policy examples/go1/policy.onnx   --obs examples/go1/obs_wide_box.yaml --runs 600 --out fallcheck_out/go1_policy
fallcheck run --model $MODEL --policy examples.policies:zero     --obs examples/go1/obs_wide_box.yaml --runs 600 --out fallcheck_out/go1_zero --no-render
fallcheck compare fallcheck_out/go1_policy/runs.jsonl fallcheck_out/go1_zero/runs.jsonl
