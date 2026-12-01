#!/usr/bin/env bash
# Interleave whole systems session by session.
#
#   SESSIONS=5 ./rounds.sh run-kafila.sh run-exo.sh run-petals.sh
#
# Each argument is a script that sets a sweep's environment and runs it
# (planner-sweep.sh, exo-sweep.sh or petals-sweep.sh). Round i runs session i
# of every script in turn, through ONLY_SESSION, so the three systems sample the
# same stretches of a wide-area network rather than one system the morning and
# another the afternoon. A sweep merges a cell once its last session is in, and
# a session already on disk is skipped, so an interrupted run resumes by being
# started again. A STOP file in any sweep's OUT ends the run after that sweep.
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: SESSIONS=5 $0 SCRIPT [SCRIPT ...]" >&2; exit 2; }
SESSIONS="${SESSIONS:-5}"
for i in $(seq 1 "$SESSIONS"); do
  for script in "$@"; do
    printf '\n\033[1m=== round %d of %d: %s\033[0m\n' "$i" "$SESSIONS" "$script"
    ONLY_SESSION="$i" SESSIONS="$SESSIONS" bash "$script"
    rc=$?
    # 3 is a sweep stopping on its STOP file.
    if [ "$rc" -eq 3 ]; then echo "stopped by a STOP file"; exit 3; fi
  done
done
exit 0
