# Use the embodied-studio CLI in this shell (bash or zsh): source scripts/activate.sh
_es_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
. "$_es_root/runtime/control-env/bin/activate"
if [ -f "$_es_root/deploy/environment.sh" ]; then
  . "$_es_root/deploy/environment.sh"
fi
# The agent client releases scripts/install_studio.sh installed or selected last: runtime/tools/<name> links to each.
for _es_client in kimi grok agy; do
  if [ -d "$_es_root/runtime/tools/$_es_client" ]; then
    PATH="$_es_root/runtime/tools/$_es_client:$PATH"
  fi
done
# Antigravity CLI would otherwise replace itself in its release folder with its newest release.
export PATH AGY_CLI_DISABLE_AUTO_UPDATE=1
# Before Studio's first start writes deploy/, the selected Codex is the native model client.
_es_codex="$_es_root/runtime/tools/codex/codex"
if [ -z "${EMBODIED_STUDIO_AGENT_EXECUTABLE:-}" ] && [ -f "$_es_codex" ]; then
  export EMBODIED_STUDIO_AGENT_EXECUTABLE="$_es_codex"
fi
unset _es_root _es_client _es_codex
