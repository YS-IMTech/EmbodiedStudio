#!/usr/bin/env bash
# Step 2 of 4: install the simulator (Isaac Sim and Isaac Lab) in runtime/native-env. Linux x86_64 with an NVIDIA GPU.
# Asks once whether you accept the NVIDIA Omniverse License Agreement; --accept-eula answers yes without a prompt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
"${PYTHON:-python3.11}" scripts/setup/install_simulator.py "$@"
