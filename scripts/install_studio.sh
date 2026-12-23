#!/usr/bin/env bash
# Step 1 of 4: install Studio, Blender and the newest release of every agent client in runtime/;
# --client NAME=VERSION installs or selects a given release of one client.
# Needs Python 3.11 (set PYTHON to use another interpreter path) and npm for Kimi Code and Grok CLI.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
"${PYTHON:-python3.11}" scripts/setup/install_studio.py "$@"
