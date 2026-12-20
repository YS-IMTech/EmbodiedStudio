#!/usr/bin/env bash
# Step 3 of 4: download the RoboCha-40 tasks and their assets to datasets/robocha-40 (or --root), then verify their
# file sizes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
cli=runtime/control-env/bin/embodied-studio
[ -x "$cli" ] || { echo "Run bash scripts/install_studio.sh first." >&2; exit 1; }
# The status check reads the same --root as the download.
root=
previous=
for argument in "$@"; do
  case $previous in --root) root=$argument ;; esac
  case $argument in --root=*) root=${argument#--root=} ;; -h | --help) exec "$cli" benchmark download "$@" ;; esac
  previous=$argument
done
"$cli" benchmark download "$@"
"$cli" benchmark status ${root:+--root "$root"}
