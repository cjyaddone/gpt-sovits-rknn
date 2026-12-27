#!/usr/bin/env bash
# Host checks require Python 3.11+, Node.js and Bash. No weights or board required.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m compileall -q tools scripts tests
python -m unittest discover -s tests -v
python scripts/report.py
node --check tools/v5turbo_webui_static/app.js
node --check scripts/measure-playback.cjs
for script in scripts/*.sh; do
    bash -n "$script"
done
