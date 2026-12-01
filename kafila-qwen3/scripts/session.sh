#!/bin/bash
# Run a model across several machines on a local network.
#
# One machine hosts and the others join. The host divides the model in
# proportion to what each machine says it can hold, tells everyone which blocks
# they own and who to forward to, and serves the chat interface and console.
#
#   scripts/session.sh host [model] [members]   # on the machine that will prompt
#   scripts/session.sh join <host-ip> [port]    # on every other machine
#   scripts/session.sh stop
#
# A machine that already has the model runs from it. One that does not fetches
# the blocks it was assigned and nothing else, so joining a session for a model
# you have never pulled works -- it costs a download proportional to the share
# this machine will hold, not to the whole model.
#
# The head is the only machine that answers prompts; every other node proxies to
# it, so there is one place to ask and many machines behind it. Several requests
# can be in flight at once -- a split model spends most of each token waiting on
# the network, and that is where another request's work goes.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLLAMA="${OLLAMA_BIN:-$ROOT/ollama}"

SESSION_PORT="${SESSION_PORT:-9400}"   # where joins are accepted
RING_PORT="${RING_PORT:-9301}"         # where this machine takes ring frames
RETURN_PORT="${RETURN_PORT:-9310}"     # where the head takes the returning frame
SERVE_PORT="${SERVE_PORT:-9300}"       # chat interface and console, host only
TRACE="${TRACE:-/tmp/kafila-session/trace.ndjson}"

have_binary() {
    [ -x "$OLLAMA" ] || {
        echo "no ollama binary at $OLLAMA — run: go build -o ollama ." >&2
        exit 1
    }
}

# lan_ip prints the address other machines on this network can reach, which is
# not necessarily the one `hostname` resolves to.
lan_ip() {
    local ip
    for dev in $(route -n get default 2>/dev/null | awk '/interface:/{print $2}') en0 en1; do
        ip=$(ipconfig getifaddr "$dev" 2>/dev/null) && [ -n "$ip" ] && { echo "$ip"; return; }
    done
    echo "127.0.0.1"
}

host_session() {
    have_binary
    local model="${1:-qwen3-mlx:0.6b}" members="${2:-2}"
    mkdir -p "$(dirname "$TRACE")"

    local ip
    ip=$(lan_ip)

    echo
    echo "  hosting a $members-machine session for $model"
    echo "  on every other machine, run:"
    echo
    echo "      scripts/session.sh join $ip"
    echo
    echo "  chat and console will be at http://127.0.0.1:$SERVE_PORT"
    echo "  first run may prompt for permission to accept incoming connections"
    echo

    exec "$OLLAMA" runner --session --host \
        --model "$model" --members "$members" \
        --listen ":$SESSION_PORT" --port "$RING_PORT" \
        --return-port "$RETURN_PORT" --serve "$SERVE_PORT" \
        --trace "$TRACE"
}

join_session() {
    have_binary
    local host="${1:-}" port="${2:-$RING_PORT}"
    [ -n "$host" ] || { echo "usage: $0 join <host-ip> [port]" >&2; exit 2; }
    [[ "$host" == *:* ]] || host="$host:$SESSION_PORT"

    echo
    echo "  joining $host, will serve blocks on port $port"
    echo

    exec "$OLLAMA" runner --session --join "$host" --port "$port"
}

stop_session() {
    pkill -f "ollama runner --session" 2>/dev/null
    sleep 1
    echo "stopped"
}

case "${1:-}" in
    host) shift; host_session "$@" ;;
    join) shift; join_session "$@" ;;
    stop) stop_session ;;
    *)    echo "usage: $0 {host [model] [members] | join <host-ip> [port] | stop}" >&2; exit 2 ;;
esac
