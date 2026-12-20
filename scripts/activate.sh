# Use the embodied-studio CLI in this shell (bash or zsh): source scripts/activate.sh
_es_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
. "$_es_root/runtime/control-env/bin/activate"
if [ -f "$_es_root/deploy/environment.sh" ]; then
  . "$_es_root/deploy/environment.sh"
fi
# Before Studio's first start writes deploy/, the installed Codex is the native model client.
if [ -z "${EMBODIED_STUDIO_AGENT_EXECUTABLE:-}" ]; then
  _es_codex="$(find "$_es_root/runtime/tools" -path "*/package/vendor/x86_64-unknown-linux-musl/bin/codex" -type f \
    2>/dev/null | sort -V | tail -n 1)"
  if [ -n "$_es_codex" ]; then
    export EMBODIED_STUDIO_AGENT_EXECUTABLE="$_es_codex"
  fi
  unset _es_codex
fi
unset _es_root
