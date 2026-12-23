#!/usr/bin/env bash
# Step 4 of 4: start Studio at http://127.0.0.1:8080. The first run writes the deployment profile in deploy/.
# Extra arguments go to `embodied-studio studio start`, for example --port 8081.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cli=runtime/control-env/bin/embodied-studio
[ -x "$cli" ] || { echo "Run bash scripts/install_studio.sh first." >&2; exit 1; }
[ -x runtime/native-env/bin/python ] || { echo "Run bash scripts/install_simulator.sh first." >&2; exit 1; }
eula=runtime/native-env/lib/python3.11/site-packages/isaacsim/kit/EULA_ACCEPTED
if [ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ] && ! grep -qixE "y|yes|1" "$eula" 2>/dev/null; then
  echo "Isaac Sim needs your acceptance of the NVIDIA Omniverse License Agreement." >&2
  echo "Run bash scripts/install_simulator.sh, which asks for it once." >&2
  exit 1
fi
if [ ! -f deploy/profiles.json ]; then
  assets=${EMBODIED_STUDIO_BENCHMARKS:-datasets/robocha-40}/assets
  [ -d "$assets" ] || { echo "Run bash scripts/download_robocha40.sh first." >&2; exit 1; }
  # runtime/tools/codex links to the Codex release scripts/install_studio.sh installed or selected last.
  codex=runtime/tools/codex/codex
  blender=$(ls runtime/tools/blender-*-linux-x64/blender | sort -V | tail -n 1)
  "$cli" environment configure --output deploy --write-root "$PWD" --agent-executable "$codex" --blender "$blender" \
    --sim-python runtime/native-env/bin/python --policy-python runtime/control-env/bin/python \
    --assets-root "$assets"
fi
set +u
# The deployment's paths and the selected agent clients, as in a shell that ran scripts/activate.sh.
# shellcheck disable=SC1091
. scripts/activate.sh
set -u
exec "$cli" studio start "$@"
