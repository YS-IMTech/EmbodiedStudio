#!/usr/bin/env bash
# Step 1 of 4: install Studio, the model clients, Codex and Blender in runtime/.
# Needs Python 3.11 (set PYTHON to use another interpreter path).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
"${PYTHON:-python3.11}" scripts/setup/install_studio.py "$@"
