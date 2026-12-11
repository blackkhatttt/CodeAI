#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENT_FILE="$REPO_DIR/agent/unicodeai_agent.py"

if [[ ! -f "$AGENT_FILE" ]]; then
  printf 'No encuentro el agente: %s\n' "$AGENT_FILE" >&2
  exit 1
fi

if [[ -z "${PREFIX:-}" ]]; then
  printf 'No encuentro PREFIX. Ejecuta este instalador desde Termux.\n' >&2
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  printf 'Falta Python. Instálalo con: pkg install python\n' >&2
  exit 1
fi

mkdir -p "$PREFIX/bin"
LAUNCHER="$PREFIX/bin/UniCodeAI"
printf -v escaped_repo '%q' "$REPO_DIR"

cat > "$LAUNCHER" <<EOF
#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

PROJECT_DIR="\${UNICODEAI_HOME:-$escaped_repo}"
AGENT_FILE="\$PROJECT_DIR/agent/unicodeai_agent.py"

if [[ ! -f "\$AGENT_FILE" ]]; then
  printf 'No encuentro el agente en %s\\n' "\$AGENT_FILE" >&2
  printf 'Actualiza UNICODEAI_HOME o vuelve a ejecutar termux/install.sh.\\n' >&2
  exit 1
fi

exec python "\$AGENT_FILE" "\$@"
EOF

chmod 755 "$LAUNCHER"
# Provide both spellings; Termux commands are case-sensitive.
ln -sf "$LAUNCHER" "$PREFIX/bin/unicodeai"
printf 'Comandos instalados: UniCodeAI y unicodeai\n'
printf 'Proyecto: %s\n' "$REPO_DIR"
printf 'Ahora puedes ejecutar cualquiera de los dos comandos desde cualquier carpeta.\n'
