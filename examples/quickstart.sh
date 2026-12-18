#!/usr/bin/env bash
# Runs the whole example: check the pre-trained policy on the example robot, then open the report.
# Run it from anywhere:  bash examples/quickstart.sh      (needs: pip install fallcheck, or pip install -e .)
set -euo pipefail
cd "$(dirname "$0")/.."

fallcheck run \
  --model examples/quadruped.xml \
  --policy examples/policy.onnx \
  --obs examples/obs.yaml \
  --runs 300 \
  --out fallcheck_out

# Open the report in your browser (works on Linux, macOS and Windows git-bash).
python -c "import os, webbrowser; webbrowser.open('file://' + os.path.abspath('fallcheck_out/report.html'))"
