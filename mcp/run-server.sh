#!/usr/bin/env bash
#
# run-server.sh — start the sse-mcp server (the read-only MCP of the SSE API).
#
# A launcher for mcp/: it loads an .env, picks a python which can import
# sse_mcp, and runs the server in the foreground (Ctrl+C stops it).  The server
# talks to the SSE REST API over HTTP, so this machine needs no Django, no
# Milvus and no model service — only a venv with the module and an .env.
#
# Difference to ./run-models.sh: the .env is read from the directory the script
# is STARTED FROM, not from the one it lives in.  One copy of mcp/ therefore
# serves any number of deployments — keep the script with the code, keep the .env
# where you run it:
#
#   /opt/sse/mcp/run-server.sh                   # reads /opt/sse/mcp/.env
#   cd /srv/sse && /opt/sse/mcp/run-server.sh    # reads /srv/sse/.env
#
# which is also what the "Working directory" field of an MCP client
# (PyCharm, Claude Desktop, VS Code, Copilot CLI) decides for you.  The .env
# wins over the variables you pass in front of the command; the flags below win
# over the .env.
#
# Usage:
#   ./run-server.sh                    # the transport and the host come from .env
#   ./run-server.sh http               # ... forced to streamable HTTP
#   ./run-server.sh --port 8272        # ... on another port
#   ./run-server.sh --check            # log in, probe /api/healthz, list collections
#   ./run-server.sh --dry-run          # show the resolved command, start nothing
#   ./run-server.sh --help
#
# Flags:
#   --transport T     stdio | http         (SSE_MCP_TRANSPORT, default stdio)
#   --host ADDR       bind address         (SSE_MCP_HTTP_HOST, default 127.0.0.1)
#   --port PORT       bind port            (SSE_MCP_HTTP_PORT, default 8272)
#   --path PATH       http endpoint        (SSE_MCP_HTTP_PATH, default /mcp)
#   --log-level L     DEBUG|INFO|WARNING|ERROR (SSE_MCP_LOG_LEVEL, default INFO)
#   --env-file FILE   the file to source   (default ./.env; missing is not an error)
#   --no-env          start from the environment alone, source nothing
#   --python PATH     use exactly this interpreter (no guessing)
#   --venv DIR        use exactly this venv (no guessing)
#   --no-venv         skip the venvs, use the system python
#   --check           probe the deployment once and exit (sse-mcp --check)
#   -n|--dry-run      print what would run and exit
#   -h|--help         this text
#
# The log of this script goes to stderr in every mode, and the dry-run line goes
# to stdout: over stdio, stdout of the server is the JSON-RPC channel and one
# stray line in it breaks the handshake.
#
# A shared deployment on another machine (say 192.168.100.67) wants http bound
# somewhere other than the loopback, and http REQUIRES the credentials — over
# stdio a missing password is only a warning, because there the client starts
# the process itself:
#
#   SSE_API_HOST=http://192.168.100.67:8271
#   SSE_MCP_TRANSPORT=http
#   SSE_MCP_HTTP_HOST=0.0.0.0
#   SSE_MCP_HTTP_PORT=8272
#   SSE_MCP_USERNAME=mcp_service
#   SSE_MCP_PASSWORD=...
#   SSE_MCP_AUTH_TOKEN=<output of openssl rand -hex 32>
#   SSE_MCP_PUBLIC_URL=https://mcp.example.com/mcp
#
# Ports in use around it: 8271 the API, 8280 the model service, 8272 this
# server.  MCP client authentication is separate from SSE_API_TOKEN.  For one
# trusted group set SSE_MCP_AUTH_TOKEN (32+ chars) and SSE_MCP_PUBLIC_URL; for
# per-user permissions/history set SSE_MCP_PASSTHROUGH_AUTH=true and send each
# user's SSE bearer token.  A non-loopback bind without either requires the
# explicit SSE_MCP_ALLOW_UNAUTHENTICATED_HTTP=true proxy opt-in.
#
set -euo pipefail

MODULE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" >/dev/null 2>&1 && pwd -P)"
ROOT_DIR="$(cd -- "$MODULE_DIR/.." >/dev/null 2>&1 && pwd -P)"
RUN_DIR="$PWD"

# ---------- logging ----------
if [[ -t 1 ]]; then
  C_INFO=$'\e[32m'; C_WARN=$'\e[33m'; C_ERR=$'\e[31m'; C_DIM=$'\e[2m'; C_RST=$'\e[0m'
else
  C_INFO=""; C_WARN=""; C_ERR=""; C_DIM=""; C_RST=""
fi
log()  { printf '%s[INFO]%s %s\n' "$C_INFO" "$C_RST" "$*" >&2; }
warn() { printf '%s[WARN]%s %s\n' "$C_WARN" "$C_RST" "$*" >&2; }
err()  { printf '%s[ERR ]%s %s\n' "$C_ERR" "$C_RST" "$*" >&2; }
step() { printf '\n%s==> %s%s\n' "$C_DIM" "$*" "$C_RST" >&2; }

# ---------- helpers ----------
# "usage", not "help": help is a bash builtin, and a function of that name does
# not exist yet while the options are parsed (the parse loop is below it).
usage() {
  awk 'NR==1{next} /^set -euo pipefail/{exit} {sub(/^# ?/,""); print}' "$0"
}

# ---------- parsing ----------
TRANSPORT_OPT=""; HOST_OPT=""; PORT_OPT=""; PATH_OPT=""; LOG_LEVEL_OPT=""
ENV_FILE_OPT=""; NO_ENV=0
PY_OPT=""; VENV_DIR="$MODULE_DIR/.venv"; VENV_MODE="auto"
CHECK=0; DRY_RUN=0

while (( $# > 0 )); do
  case "$1" in
    --transport)  shift; [[ $# -gt 0 ]] || { err "--transport requires stdio|http"; exit 1; }; TRANSPORT_OPT="$1" ;;
    --host)       shift; [[ $# -gt 0 ]] || { err "--host requires an address"; exit 1; }; HOST_OPT="$1" ;;
    --port)       shift; [[ $# -gt 0 ]] || { err "--port requires a number"; exit 1; }; PORT_OPT="$1" ;;
    --path)       shift; [[ $# -gt 0 ]] || { err "--path requires a value"; exit 1; }; PATH_OPT="$1" ;;
    --log-level)  shift; [[ $# -gt 0 ]] || { err "--log-level requires a value"; exit 1; }; LOG_LEVEL_OPT="$1" ;;
    --env-file)   shift; [[ $# -gt 0 ]] || { err "--env-file requires a path"; exit 1; }; ENV_FILE_OPT="$1" ;;
    --no-env)     NO_ENV=1 ;;
    --python)     shift; [[ $# -gt 0 ]] || { err "--python requires a path"; exit 1; }; PY_OPT="$1" ;;
    --venv)       shift; [[ $# -gt 0 ]] || { err "--venv requires a directory"; exit 1; }; VENV_DIR="$1"; VENV_MODE="force" ;;
    --no-venv)    VENV_MODE="off" ;;
    --check)      CHECK=1 ;;
    -n|--dry-run) DRY_RUN=1 ;;
    stdio|http)   TRANSPORT_OPT="$1" ;;
    -h|--help|help) usage; exit 0 ;;
    *) err "Unknown option: $1"; usage; exit 1 ;;
  esac
  shift
done

if [[ -n "$TRANSPORT_OPT" ]]; then
  case "$TRANSPORT_OPT" in
    stdio|http|streamable-http) ;;
    *) err "--transport has to be stdio or http, got: $TRANSPORT_OPT"; exit 1 ;;
  esac
fi
if [[ -n "$ENV_FILE_OPT" ]]; then
  case "$ENV_FILE_OPT" in
    /*) ENV_FILE="$ENV_FILE_OPT" ;;
    *)  ENV_FILE="$RUN_DIR/$ENV_FILE_OPT" ;;
  esac
else
  ENV_FILE="$RUN_DIR/.env"
fi

# ---------- the environment ----------
load_env() {
  if [[ "$NO_ENV" == "1" ]]; then
    log "--no-env: nothing is sourced"
    return 0
  fi
  if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ENV_FILE"
    set +a
    log "Loaded the variables from $ENV_FILE"
  else
    warn "No $ENV_FILE — starting from the environment alone"
  fi
}

# ---------- the interpreter ----------
# The module is importable from the checkout as well, so a venv is a
# convenience and not a requirement: src/ goes onto PYTHONPATH either way.
prepare_path() {
  local -a parts=("$MODULE_DIR/src")
  if [[ -d "$ROOT_DIR/sse_lib/src" ]]; then
    parts+=("$ROOT_DIR/sse_lib/src")
  fi
  local join="" part
  for part in ${parts[@]+"${parts[@]}"}; do
    if [[ -z "$join" ]]; then join="$part"; else join="$join:$part"; fi
  done
  export PYTHONPATH="$join${PYTHONPATH:+:$PYTHONPATH}"
}

has_deps() {
  "$1" -c '
import sse_lib, sse_mcp.server
from sse_lib.options import DEFAULT_MULTI_COLLECTION_MODE
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
' >/dev/null 2>&1
}

# An activated venv shadows the system python: "command -v python3" then names
# the venv — the very interpreter we are looking away from.  PATH is therefore
# walked by hand and every venv directory is skipped.
system_python() {
  local name="$1" part
  local -a parts=()
  local IFS=':'
  set -f
  parts=(${PATH:-})
  set +f
  for part in ${parts[@]+"${parts[@]}"}; do
    [[ -n "$part" ]] || continue
    case "$part" in
      "$VENV_DIR"/bin|"$MODULE_DIR"/.venv/bin|"$ROOT_DIR"/.venv/bin|"$ROOT_DIR"/venv/bin|"${VIRTUAL_ENV:-/nonexistent}"/bin) continue ;;
    esac
    if [[ -x "$part/$name" ]]; then printf '%s\n' "$part/$name"; return 0; fi
  done
  return 1
}

# The interpreters to try in turn: the venvs first, then a python from outside
# every venv.  VENV_MODE: auto (both) | force (only --venv) | off (system only).
# On success PICKED_PY is the winner; on failure PROBED says what was tried and
# why each one was rejected — "-x" alone is not enough, because a venv whose
# python is a symlink into a CIFS mount can be executable and still broken.
PICKED_PY=""
PROBED=()
pick_python() {
  local -a candidates=()
  local name found

  if [[ "$VENV_MODE" != "off" ]]; then
    if [[ "$VENV_MODE" == "auto" && -n "${VIRTUAL_ENV:-}" ]]; then
      candidates+=("$VIRTUAL_ENV/bin/python3" "$VIRTUAL_ENV/bin/python")
    fi
    candidates+=("$VENV_DIR/bin/python3" "$VENV_DIR/bin/python")
    if [[ "$VENV_MODE" == "auto" ]]; then
      candidates+=("$ROOT_DIR/.venv/bin/python3" "$ROOT_DIR/.venv/bin/python")
    fi
  fi
  if [[ "$VENV_MODE" != "force" ]]; then
    for name in python3 python; do
      if found="$(system_python "$name")"; then candidates+=("$found"); fi
    done
  fi

  PROBED=()
  local seen=$'\n' py identity
  for py in ${candidates[@]+"${candidates[@]}"}; do
    [[ -n "$py" ]] || continue
    if [[ ! -e "$py" ]]; then
      PROBED+=("$py — not present")
      continue
    fi
    if [[ ! -x "$py" ]]; then
      PROBED+=("$py — not executable")
      continue
    fi
    # python3 and python inside one venv share sys.prefix; two distinct
    # venvs often share the same resolved base binary and MUST both be tried.
    identity="$("$py" -c 'import sys; print(sys.prefix)' 2>/dev/null || true)"
    if [[ -z "$identity" ]]; then
      PROBED+=("$py — cannot execute Python")
      continue
    fi
    case "$seen" in *$'\n'"$identity"$'\n'*) continue ;; esac
    seen+="$identity"$'\n'
    if ! has_deps "$py"; then
      PROBED+=("$py — incompatible or missing sse_mcp/sse-lib/MCP SDK (need sse-lib>=0.1.5, mcp>=2.3)")
      continue
    fi
    PICKED_PY="$py"
    return 0
  done
  return 1
}

# ---------- the server ----------
main() {
  load_env

  # The flags are applied after .env, which makes them win over the file.
  if [[ -n "$TRANSPORT_OPT" ]]; then export SSE_MCP_TRANSPORT="$TRANSPORT_OPT"; fi
  if [[ -n "$HOST_OPT" ]];      then export SSE_MCP_HTTP_HOST="$HOST_OPT"; fi
  if [[ -n "$PORT_OPT" ]];      then export SSE_MCP_HTTP_PORT="$PORT_OPT"; fi
  if [[ -n "$PATH_OPT" ]];      then export SSE_MCP_HTTP_PATH="$PATH_OPT"; fi
  if [[ -n "$LOG_LEVEL_OPT" ]]; then export SSE_MCP_LOG_LEVEL="$LOG_LEVEL_OPT"; fi

  export SSE_MCP_TRANSPORT="${SSE_MCP_TRANSPORT:-stdio}"
  export SSE_MCP_HTTP_HOST="${SSE_MCP_HTTP_HOST:-127.0.0.1}"
  export SSE_MCP_HTTP_PORT="${SSE_MCP_HTTP_PORT:-8272}"
  export SSE_MCP_HTTP_PATH="${SSE_MCP_HTTP_PATH:-/mcp}"
  export SSE_MCP_LOG_LEVEL="${SSE_MCP_LOG_LEVEL:-INFO}"

  local is_http=0
  case "$SSE_MCP_TRANSPORT" in
    http|streamable-http) is_http=1 ;;
  esac

  # Both of these config.py rejects as well; the script only adds the name of
  # the file they were supposed to come from.
  if [[ -z "${SSE_API_HOST:-}" ]]; then
    err "SSE_API_HOST is unset — the base URL of the SSE API belongs in $ENV_FILE"
    exit 1
  fi
  local passthrough=0
  case "${SSE_MCP_PASSTHROUGH_AUTH:-}" in
    1|true|TRUE|yes|YES|on|ON) passthrough=1 ;;
  esac
  if [[ "$is_http" == "1" && "$passthrough" != "1" && -z "${SSE_API_TOKEN:-}" ]]; then
    if [[ -z "${SSE_MCP_USERNAME:-}" || -z "${SSE_MCP_PASSWORD:-}" ]]; then
      err "sse-mcp over http needs SSE_API_TOKEN or SSE_MCP_USERNAME/PASSWORD in $ENV_FILE,"
      err "or SSE_MCP_PASSTHROUGH_AUTH=true so each caller supplies an SSE bearer token"
      exit 1
    fi
  fi

  prepare_path

  local py="" py_label=""
  if [[ -n "$PY_OPT" ]]; then
    [[ -x "$PY_OPT" ]] || { err "Not executable: $PY_OPT"; exit 1; }
    has_deps "$PY_OPT" || { err "$PY_OPT cannot import sse_mcp/sse_lib"; exit 1; }
    py="$PY_OPT"
    py_label="--python"
  else
    if ! pick_python; then
      err "No interpreter which can import sse_mcp and sse_lib.  Tried:"
      local probe
      for probe in ${PROBED[@]+"${PROBED[@]}"}; do err "  $probe"; done
      err "Install the module into a venv:"
      err "  cd $MODULE_DIR && uv venv .venv --python 3.12"
      err "  uv pip install -p .venv/bin/python ../sse_lib ."
      err "Or point at another interpreter: ./run-server.sh --python /path/to/python"
      exit 1
    fi
    py="$PICKED_PY"
    case "$py" in
      "$VENV_DIR"/bin/*|"${VIRTUAL_ENV:-/nonexistent}"/bin/*|"$ROOT_DIR"/.venv/bin/*)
        py_label="venv" ;;
      *) py_label="system" ;;
    esac
  fi

  if [[ "$is_http" == "1" ]]; then
    step "sse-mcp over streamable HTTP → http://${SSE_MCP_HTTP_HOST}:${SSE_MCP_HTTP_PORT}${SSE_MCP_HTTP_PATH}"
  else
    step "sse-mcp over stdio (a client spawns this process)"
  fi
  if [[ "$NO_ENV" == "1" ]]; then
    log "env file:    none (--no-env)"
  else
    log "env file:    $ENV_FILE"
  fi
  log "interpreter: $py ($py_label)"
  log "api:         ${SSE_API_HOST:-<SSE_API_HOST is unset>}/${SSE_API_PREFIX:-api} (${SSE_API_LANGUAGE:-pl}, ${SSE_API_TIMEOUT:-60}s)"
  if [[ "$passthrough" == "1" ]]; then
    log "credentials: caller Bearer token (passthrough, per-user history)"
  elif [[ -n "${SSE_API_TOKEN:-}" ]]; then
    log "credentials: SSE_API_TOKEN"
  elif [[ -n "${SSE_MCP_USERNAME:-}" && -n "${SSE_MCP_PASSWORD:-}" ]]; then
    log "credentials: $SSE_MCP_USERNAME (logs in on the first tool call)"
  else
    warn "credentials: none — the first tool call will answer 401"
  fi
  log "log level:   $SSE_MCP_LOG_LEVEL (stderr)"
  if [[ "$is_http" != "1" ]]; then
    log "hint:        to try it by hand, --check or --transport http"
  fi

  local -a argv=(-m sse_mcp)
  if [[ "$CHECK" == "1" ]]; then
    argv+=(--check)
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    log "Dry run — nothing was started:"
    printf '    PYTHONPATH=%s %s\n' "$PYTHONPATH" "$py ${argv[*]}"
    exit 0
  fi

  exec "$py" "${argv[@]}"
}

main "$@"
