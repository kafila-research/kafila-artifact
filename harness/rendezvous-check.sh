#!/usr/bin/env bash
# Is the rendezvous usable from here?
#
#   ./rendezvous-check.sh <host> [port]
#
# Run it from a machine that is not the rendezvous, and from each machine that
# will join a session -- what it reports is partly a property of the network it
# is run from.
#
# The work is done by rvcheck, which runs the same reachability probe a joining
# member runs. Approximating that with a datagram of roughly the right shape
# does not work: the server ignores anything that is not a probe, and the check
# then reports a closed port that is open.
set -euo pipefail

HOST="${1:?usage: rendezvous-check.sh <host> [port]}"
PORT="${2:-443}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec go run "$HERE/rvcheck" "$HOST:$PORT"
