#!/usr/bin/env bash
# Legacy exo on the same fleet, measured the way planner-sweep.sh measures Kafila.
#
#   EXO_FLEET="name:ssh:addr:grpc:api:store[:env] ..." OUT=results-exo ./exo-sweep.sh
#
# The exo baseline: exo over a mesh VPN on the
# same machines and model. This is the archived pre-1.0 exo (exo-explore/ex-exo,
# pinned at e4238f9 by exo-provision.sh), the version that runs on NVIDIA
# through tinygrad and talks gRPC over ordinary TCP. exo 1.0 needs Macs on
# Thunderbolt and cannot run on a rented NVIDIA fleet at all.
#
# What exo decides is fixed: it sorts the machines by memory, largest first,
# gives each a share of the layers in proportion to its memory, and checks
# nothing fits. So a cell here is a model under exo, with no allocation to vary.
# Every machine runs exo's tinygrad engine, the Mac included, so every weight is
# fp16 (tinygrad casts bf16 to fp16 on load). On a Mac exo would otherwise pick
# MLX with a 4-bit download, and the cluster would mix precisions.
#
# EXO_FLEET lists the machines, the first is where requests are sent:
#
#   name    how the machine appears in the results
#   ssh     an ssh host, or LOCAL for this machine
#   addr    the address the other machines dial it on: its Tailscale address
#           on a rented fleet, 127.0.0.1 for a local test
#   grpc    the port exo's gRPC server listens on; api, its ChatGPT API port
#   store   where its exo models, logs and peers file go (EXO_HOME)
#   env     the Python environment exo is installed in (default /root/exo-env)
#
# Each session starts every node afresh, so its rings and links are its own,
# waits for exo's topology to hold every node, warms with one unmeasured
# request, then measures as Kafila's sweep does: REPEATS prompts in turn and
# each of LOADS at once. Sessions are merged by merge_sessions.py.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/results-exo}"
[ -n "${EXO_FLEET:-}" ] || { echo "EXO_FLEET is required: \"name:ssh:addr:grpc:api:store[:env] ...\", the API node first" >&2; exit 2; }
read -r -a FLEET <<< "$EXO_FLEET"

# exo's own model names. llama-3.3-70b loads unsloth/Llama-3.3-70B-Instruct,
# the bf16 release, into tinygrad.
MODELS="${MODELS:-llama-3.3-70b}"
SESSIONS="${SESSIONS:-5}"
# ONLY_SESSION=i runs session i of every cell and no other, and merges a cell
# once all SESSIONS have a result. rounds.sh uses it to interleave systems:
# session 1 of Kafila, exo and Petals, then session 2 of each.
ONLY_SESSION="${ONLY_SESSION:-}"
REPEATS="${REPEATS:-5}"
LOADS="${LOADS:-1 4}"
TOKENS="${TOKENS:-64}"
TEMPERATURES="${TEMPERATURES:-0}"
# Long enough that every reply runs to TOKENS and ends on "length": a reply
# that stops early on its end-of-turn token is shorter than Kafila's and would
# flatter or penalise exo by chance.
PROMPT="${PROMPT:-Write a detailed history of the Roman Empire, from its founding to its fall.}"
SESSION_RETRIES="${SESSION_RETRIES:-1}"
# How long to wait for every node to appear in the topology, and for the first
# request, which fetches each node's weights.
FORM_TIMEOUT="${FORM_TIMEOUT:-300}"
# A warm-up in which no node computes for this long, once one has, is stalled.
STALL_TIMEOUT="${STALL_TIMEOUT:-900}"
# How many times the warm-up is asked of the same loaded nodes before the
# session is restarted (see the warm-up below).
WARM_TRIES="${WARM_TRIES:-4}"
# RUN_CAP_S caps each measured run (and load client) at that many seconds, and
# a run that reaches the cap is measured over the tokens it produced, not
# discarded (exo took about 50 s a token with the Mac swapping).
RUN_CAP_S="${RUN_CAP_S:-}"
# EXO_DEBUG sets exo's own DEBUG level on every node (logging only). Output is
# unbuffered, so a node's log holds what it printed even when it is killed.
EXO_DEBUG="${EXO_DEBUG:-}"
WARM_TIMEOUT="${WARM_TIMEOUT:-5400}"

mkdir -p "$OUT"
exec > >(tee -a "$OUT/sweep.log") 2>&1

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }
field() { echo "$1" | cut -d: -f"$2"; }
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
# SSH_CONFIG names an ssh config file for the fleet, such as the aliases a
# provider's boxes need, in place of ~/.ssh/config.
[ -n "${SSH_CONFIG:-}" ] && SSH_OPTS+=(-F "$SSH_CONFIG")
run_on() {
  local host="$1"; shift
  if [ "$host" = LOCAL ]; then bash -c "$*"; return; fi
  # A provider's ssh proxy drops connections now and then, before the command
  # runs (exit 255, "kex_exchange_identification: Connection reset"). A launch
  # lost that way lost its whole session, so a connection failure is retried;
  # anything the command itself returned is not.
  local try rc
  for try in 1 2 3; do
    ssh "${SSH_OPTS[@]}" "$host" "$*"; rc=$?
    [ "$rc" -ne 255 ] && return "$rc"
    sleep $((try * 3))
  done
  return "$rc"
}
env_of() { local e; e=$(field "$1" 7); echo "${e:-/root/exo-env}"; }

HEAD="${FLEET[0]}"
HSSH=$(field "$HEAD" 2); HAPI=$(field "$HEAD" 5)
API="http://127.0.0.1:$HAPI"

# Stopping exo: by its command line, which is the only name it has. The pattern
# is built so that it does not appear in this script's own command line.
stop_all() {
  local e
  for e in "${FLEET[@]}"; do
    run_on "$(field "$e" 2)" "pkill -f 'exo --node-[i]d' 2>/dev/null; pkill -f 'exo_time[d].py' 2>/dev/null; true" >/dev/null 2>&1 || true
  done
  sleep 3
}
trap 'echo; echo interrupted; stop_all; exit 130' INT TERM

check_stop() {
  if [ -e "$OUT/STOP" ]; then say "stopping: $(cat "$OUT/STOP" 2>/dev/null)"; stop_all; exit 3; fi
}

cell_id() {
  local id="${1}_k${#FLEET[@]}_exo"
  case "$2" in 0|0.0|"") ;; *) id="${id}_t$2" ;; esac
  echo "$id"
}

# The peers file every node reads (manual discovery). Capabilities here are
# placeholders: each node reports its own over gRPC, and exo partitions by
# what the nodes report.
peers_json() {
  python3 - "${FLEET[@]}" <<'PY'
import json, sys
peers = {}
for e in sys.argv[1:]:
    f = e.split(":")
    peers[f[0]] = {"address": f[2], "port": int(f[3]), "device_capabilities": {
        "model": "unknown", "chip": "unknown", "memory": 0, "flops": {"fp32": 0, "fp16": 0, "int8": 0}}}
print(json.dumps({"peers": peers}, indent=1))
PY
}

start_node() { # start_node <entry> <tag>
  local e="$1" tag="$2" n ss st env
  n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 6); env=$(env_of "$e")
  # Tailscale in userspace mode (exo-provision.sh) gives a rented box no
  # device for the tailnet: exo's gRPC reaches peers through its HTTP proxy,
  # where one is running, and nothing else does.
  run_on "$ss" "mkdir -p $st/log && cd $st && \
    proxy=''; [ -e $st/tailscale-proxy ] && proxy=\"grpc_proxy=\$(cat $st/tailscale-proxy) no_grpc_proxy=localhost,127.0.0.1\"; \
    tg=\$(cat $st/exo-env-vars 2>/dev/null); \
    rm -f $st/log/$tag-$n.steps.jsonl; \
    nohup env EXO_HOME=$st HF_HOME=$st/hf EXO_STEP_LOG=$st/log/$tag-$n.steps.jsonl PYTHONUNBUFFERED=1 ${EXO_DEBUG:+DEBUG=$EXO_DEBUG} \$proxy \$tg \
      $env/bin/python /tmp/kafila-harness/exo_timed.py --node-id $n --node-port $(field "$e" 4) \
      --discovery-module manual --discovery-config-path $st/peers.json --inference-engine tinygrad \
      --disable-tui --chatgpt-api-port $(field "$e" 5) --max-generate-tokens $TOKENS \
      > $st/log/$tag-$n.log 2>&1 < /dev/null &" >/dev/null 2>&1
}

# topology prints the nodes the API node knows, with what each reported.
topology() {
  run_on "$HSSH" "curl -s -m 5 $API/v1/topology" 2>/dev/null
}

# short_views prints the nodes whose own topology holds fewer than every
# machine. exo has no cluster-wide partition: each node computes the layers it
# serves from its own topology, so a node that has not yet found every peer
# computes a wider span than the rest and loads layers nobody seeded for it
# (seen once: the 4090 and 5090 loaded layers outside their spans, which
# exo then fetched whole in bf16, and tinygrad's PTX backend cannot run bf16).
short_views() {
  local e n
  for e in "${FLEET[@]}"; do
    n=$(run_on "$(field "$e" 2)" "curl -s -m 5 http://127.0.0.1:$(field "$e" 5)/v1/topology" 2>/dev/null < /dev/null | python3 -c 'import json,sys
try: print(len(json.load(sys.stdin).get("nodes") or {}))
except Exception: print(0)')
    [ "${n:-0}" -ge "${#FLEET[@]}" ] || printf '%s(%s) ' "$(field "$e" 1)" "${n:-0}"
  done
}

# all_views_whole waits, up to $1 seconds, until every node's own topology
# holds every machine; it prints the nodes still short when it gives up.
all_views_whole() {
  local t0 short; t0=$(date +%s)
  while :; do
    short=$(short_views)
    [ -z "$short" ] && return 0
    [ $(( $(date +%s) - t0 )) -ge "$1" ] && { echo "$short"; return 1; }
    sleep 5
  done
}

keep_logs() {
  local tag="$1" e n ss st
  mkdir -p "$OUT/logs/$tag"
  for e in "${FLEET[@]}"; do
    n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 6)
    run_on "$ss" "cat $st/log/$tag-$n.log 2>/dev/null" > "$OUT/logs/$tag/$n.log" 2>/dev/null
    run_on "$ss" "cat $st/log/$tag-$n.steps.jsonl 2>/dev/null" > "$OUT/logs/$tag/$n.steps.jsonl" 2>/dev/null
  done
}

# Requests go to the node exo makes the head of its ring (RSSH, RAPI, set each
# session from exo's own partition). A request that entered at any other node
# on a cold start made that node load the wrong layers and then fail on a
# reshape, and exo left the request hanging until its fifteen-minute timeout.
RSSH="$HSSH"; RAPI="$API"; RNODE=$(field "$HEAD" 1)
ask() { # ask <run|batch> <model> <clients> <temp>
  run_on "$RSSH" "EXO_ASK_MAX_S=${RUN_CAP_S:-900} python3 /tmp/kafila-harness/exo_ask.py $1 '$RAPI' '$2' $TOKENS $3 '$PROMPT' $4"
}

run_session() {
  local model="$1" temp="$2" idx="$3"
  local cell; cell="$(cell_id "$model" "$temp")_s$idx"
  local dest="$OUT/$cell.json"
  [ -s "$dest" ] && { note "skip $cell (recorded)"; return 0; }
  check_stop
  say "$cell"
  stop_all
  local e
  for e in "${FLEET[@]}"; do start_node "$e" "$cell"; done

  # Formed once the API node's topology holds every machine.
  local t0 topo="" have=0
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$FORM_TIMEOUT" ]; do
    topo=$(topology)
    have=$(echo "$topo" | python3 -c 'import json,sys
try: print(len(json.load(sys.stdin).get("nodes") or {}))
except Exception: print(0)')
    [ "$have" -ge "${#FLEET[@]}" ] && break
    sleep 5
  done
  local ready=$(( $(date +%s) - t0 ))
  if [ "$have" -lt "${#FLEET[@]}" ]; then
    note "the topology held $have of ${#FLEET[@]} machines after ${ready}s; not recorded, so it is tried again"
    keep_logs "$cell"; return 1
  fi
  # Every node, not just the API node, must see every machine.
  local short
  if ! short=$(all_views_whole $(( FORM_TIMEOUT > ready ? FORM_TIMEOUT - ready : 30 ))); then
    note "the API node saw every machine, but $short did not after $(( $(date +%s) - t0 ))s; not recorded, so it is tried again"
    keep_logs "$cell"; return 1
  fi
  ready=$(( $(date +%s) - t0 ))
  note "topology formed in ${ready}s, on every node"

  # Every node is given exactly the layers exo will assign it, computed by
  # exo's own partitioning from the topology it reports, and nothing more:
  # exo_seed.py fetches those tensors by range, as Kafila fetches its blocks,
  # where exo itself would fetch every 5 GB file that holds any of them. Nodes
  # whose tinygrad cannot cast bf16 to fp16 (exo-provision.sh marks them) get
  # them cast to fp16. Tensors already seeded are kept, so this costs a fetch
  # once per layer.
  # exo's own partition of this topology: which node heads the ring, and the
  # layers each node holds.
  local shards
  shards=$(run_on "$HSSH" "$(env_of "$HEAD")/bin/python /tmp/kafila-harness/exo_shards.py '$model' $(printf '%s' "$topo" | base64 | tr -d '\n')" 2>/dev/null | grep -E '^[^ ]+ [0-9]+ [0-9]+ [^ ]+ [0-9]+$')
  [ -n "$shards" ] || { note "could not compute exo's shards; not recorded, so it is tried again"; keep_logs "$cell"; return 1; }
  RNODE=$(echo "$shards" | head -1 | cut -d' ' -f1)
  local re; re=$(printf '%s\n' "${FLEET[@]}" | grep "^$RNODE:")
  RSSH=$(field "$re" 2); RAPI="http://127.0.0.1:$(field "$re" 5)"
  note "requests go to $RNODE, which exo makes the head of the ring"

  local e
  local pids=() line nid a b repo layers fp16
  while read -r nid a b repo layers; do
    e=$(printf '%s\n' "${FLEET[@]}" | grep "^$nid:")
    fp16=""
    # ssh would read the rest of the shard list from this loop's input.
    [ "$(run_on "$(field "$e" 2)" "test -e $(field "$e" 6)/needs-fp16-weights && echo yes" 2>/dev/null < /dev/null)" = yes ] && fp16="--fp16"
    note "$nid: layers $a-$b of $layers${fp16:+, cast to fp16}"
    run_on "$(field "$e" 2)" "$(env_of "$e")/bin/python /tmp/kafila-harness/exo_seed.py '$repo' $(field "$e" 6) $a $b $layers $fp16 > $(field "$e" 6)/log/seed-$nid.log 2>&1" < /dev/null &
    pids+=($!)
  done <<< "$shards"
  local p bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ "$bad" -eq 0 ] || { note "seeding weights failed; not recorded, so it is tried again"; keep_logs "$cell"; return 1; }
  # Seeding can take long; a node that lost a peer meanwhile would compute
  # another span, so every view is checked again just before the first request.
  if ! short=$(all_views_whole 120); then
    note "after seeding, $short no longer saw every machine; not recorded, so it is tried again"
    keep_logs "$cell"; return 1
  fi

  # Warm-up, unmeasured. It fetches each node's weights the first time, and on
  # a cold start exo can fail it (a first request racing the shard loads was
  # seen to leave a node holding both halves and crash on the next tensor), so
  # a failed warm-up restarts the session rather than being measured.
  # It runs in the background while every node's log is watched: exo leaves a
  # request hanging when a node fails, so a traceback ends the wait at once
  # rather than after WARM_TIMEOUT, which has to allow for fetching weights.
  # A tensor exo loses on a hop (a send cancelled: the receiver was still
  # loading and missed exo's 5 s health checks, or a slow link outlasted its
  # keepalive) ends that request for good, though every node then holds its
  # layers. So the warm-up is asked again of the same, now loaded, nodes, up
  # to WARM_TRIES times, rather than restarting the session and loading again.
  # exo_timed.py logs every lost send; that, or no node computing for
  # STALL_TIMEOUT, is what marks a request as lost.
  lost_count() {
    local e n=0
    for e in "${FLEET[@]}"; do
      n=$(( n + $(run_on "$(field "$e" 2)" "grep -c '\"error\": \"' $(field "$e" 6)/log/$cell-$(field "$e" 1).steps.jsonl 2>/dev/null" 2>/dev/null < /dev/null | tr -dc 0-9 || echo 0) ))
    done
    echo "$n"
  }
  local warm="" wfile wtry wpid failed steps last moved stalled lost base short
  for wtry in $(seq 1 "$WARM_TRIES"); do
    wfile=$(mktemp); base=$(lost_count); failed=""; steps=0; last=0; stalled=""; lost=""
    run_on "$RSSH" "timeout $WARM_TIMEOUT python3 /tmp/kafila-harness/exo_ask.py run '$RAPI' '$model' $TOKENS 1 '$PROMPT' $temp" > "$wfile" 2>/dev/null &
    wpid=$!; moved=$(date +%s)
    while kill -0 "$wpid" 2>/dev/null; do
      sleep 15
      for e in "${FLEET[@]}"; do
        if run_on "$(field "$e" 2)" "grep -aqE '^(ValueError|RuntimeError|KeyError|TypeError|AssertionError)|Error processing' $(field "$e" 6)/log/$cell-$(field "$e" 1).log 2>/dev/null" < /dev/null; then
          failed=$(field "$e" 1); break
        fi
      done
      [ -n "$failed" ] && break
      [ "$(lost_count)" -gt "$base" ] && { lost=yes; break; }
      steps=0
      for e in "${FLEET[@]}"; do
        steps=$(( steps + $(run_on "$(field "$e" 2)" "cat $(field "$e" 6)/log/$cell-$(field "$e" 1).steps.jsonl 2>/dev/null | wc -l" 2>/dev/null < /dev/null | tr -dc 0-9 || echo 0) ))
      done
      if [ "$steps" -ne "$last" ]; then last=$steps; moved=$(date +%s)
      elif [ "$steps" -gt 0 ] && [ $(( $(date +%s) - moved )) -ge "$STALL_TIMEOUT" ]; then
        stalled=yes; break
      fi
    done
    if [ -n "$failed" ]; then
      kill "$wpid" 2>/dev/null; run_on "$RSSH" "pkill -f 'exo_as[k].py'" >/dev/null 2>&1
      note "$failed failed during the warm-up: $(run_on "$(field "$(printf '%s\n' "${FLEET[@]}" | grep "^$failed:")" 2)" "grep -aE '^[A-Za-z]+Error' $(field "$(printf '%s\n' "${FLEET[@]}" | grep "^$failed:")" 6)/log/$cell-$failed.log | tail -1" 2>/dev/null | cut -c1-140)"
      # exo drops a peer that misses a 5 s health check (manual discovery), and
      # the nodes left then compute other spans; say so when that is what broke.
      local dropped; dropped=$(for e in "${FLEET[@]}"; do run_on "$(field "$e" 2)" "grep -aoE \"peer_id='[^']+' at [^ ]+ is not healthy\" $(field "$e" 6)/log/$cell-$(field "$e" 1).log 2>/dev/null | sed -E \"s/peer_id='([^']+)'.*/\\1/\" | sort -u | sed 's/^/$(field "$e" 1) dropped /'" < /dev/null 2>/dev/null; done | tr '\n' ';')
      [ -n "$dropped" ] && note "peers dropped during the load: $dropped"
      rm -f "$wfile"; keep_logs "$cell"; return 1
    fi
    if [ -n "$lost" ] || [ -n "$stalled" ]; then
      kill "$wpid" 2>/dev/null; run_on "$RSSH" "pkill -f 'exo_as[k].py'" >/dev/null 2>&1; rm -f "$wfile"
      note "warm-up $wtry of $WARM_TRIES: exo $([ -n "$lost" ] && echo "lost a tensor on a hop" || echo "stalled ${STALL_TIMEOUT}s"); asking again of the loaded nodes"
      # A node that was still loading missed exo's health checks and was dropped;
      # manual discovery adds it back once it answers, which the slowest loader
      # (the 3090b) took more than five minutes to do.
      if ! short=$(all_views_whole 600); then
        note "$short no longer saw every machine after 10 minutes; not recorded, so it is tried again"; keep_logs "$cell"; return 1
      fi
      continue
    fi
    wait "$wpid" 2>/dev/null; warm=$(cat "$wfile"); rm -f "$wfile"
    echo "$warm" | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("tokens") else 1)' 2>/dev/null && break
    note "warm-up $wtry of $WARM_TRIES produced nothing; asking again"; warm=""
  done
  if [ -z "$warm" ]; then
    note "no warm-up in $WARM_TRIES tries produced a reply; not recorded, so it is tried again"
    keep_logs "$cell"; return 1
  fi
  note "warm: $(echo "$warm" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["tokens"], "tokens,", d["finish_reason"])')"

  local runs="[]" r one rtry
  for ((r = 0; r < REPEATS; r++)); do
    # A run in which exo loses a tensor never finishes; it is not measured but
    # asked again (up to 3 times), so only complete runs count.
    for rtry in 1 2 3; do
      one=$(ask run "$model" 1 "$temp" 2>/dev/null)
      [ -z "$one" ] && one='{"tokens":0,"seconds":0,"tok_s":0,"text":""}'
      echo "$one" | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("finish_reason") == "length" else 1)' 2>/dev/null && break
      # With RUN_CAP_S a run is measured over what it produced in that time:
      # on a fleet where exo takes tens of seconds a token, 64 would take hours.
      if [ -n "${RUN_CAP_S:-}" ] && echo "$one" | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("tokens") and d.get("seconds",0) >= 0.95*float(sys.argv[1]) else 1)' "$RUN_CAP_S" 2>/dev/null; then
        note "run $((r + 1)) reached the ${RUN_CAP_S}s cap at $(echo "$one" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tokens"))') tokens; measured over that"
        break
      fi
      note "run $((r + 1)) try $rtry stopped at $(echo "$one" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tokens"))' 2>/dev/null) of $TOKENS tokens (exo lost a tensor); not measured, asked again"
      one=""; all_views_whole 300 >/dev/null || break
    done
    if [ -z "$one" ]; then
      note "run $((r + 1)) did not complete in 3 tries; not recorded, so the session is tried again"
      keep_logs "$cell"; return 1
    fi
    runs=$(python3 -c 'import json,sys; a=json.loads(sys.argv[1]); a.append(json.loads(sys.argv[2])); print(json.dumps(a))' "$runs" "$one")
    printf '     run %d: %s\n' "$((r + 1))" "$(echo "$one" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("%.1f tok/s, %s tokens, %s" % (d["tok_s"], d["tokens"], d.get("finish_reason")))')"
  done
  local loads="[]" c agg
  for c in $LOADS; do
    local ltry
    for ltry in 1 2 3; do
      agg=$(ask batch "$model" "$c" "$temp" 2>/dev/null)
      # As for single runs: a client cut short is a lost tensor, not load.
      echo "$agg" | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d["per_client"] and all(r.get("finish_reason") == "length" for r in d["per_client"]) else 1)' 2>/dev/null && break
      # With RUN_CAP_S a load test, like a single run, is measured over what it
      # produced: every client either finished or ran to the cap. (Before
      # 2026-12-01 the load path lacked this, so capped clients were logged as
      # lost tensors and the session thrown away.)
      if [ -n "${RUN_CAP_S:-}" ] && echo "$agg" | python3 -c 'import json,sys; d=json.load(sys.stdin); cap=float(sys.argv[1]); pc=d.get("per_client") or []; sys.exit(0 if pc and all(r.get("finish_reason") == "length" or r.get("seconds",0) >= 0.95*cap for r in pc) else 1)' "$RUN_CAP_S" 2>/dev/null; then
        note "load $c reached the ${RUN_CAP_S}s cap; measured over what each client produced"
        break
      fi
      note "load $c try $ltry: a client stopped short of $TOKENS tokens (exo lost a tensor); not measured, asked again"
      agg=""; all_views_whole 300 >/dev/null || break
    done
    if [ -z "$agg" ]; then
      note "load $c did not complete in 3 tries; not recorded, so the session is tried again"
      keep_logs "$cell"; return 1
    fi
    loads=$(python3 -c 'import json,sys; a=json.loads(sys.argv[1]); a.append(json.loads(sys.argv[2])); print(json.dumps(a))' "$loads" "$agg")
    note "load $c: $(echo "$agg" | python3 "$HERE/load_line.py")"
  done
  topo=$(topology)
  keep_logs "$cell"

  python3 - "$dest" "$cell" "$model" "${#FLEET[@]}" "$ready" "$runs" "$loads" "$topo" "$temp" "$TOKENS" "$RNODE" <<'PY' || { note "not recorded, so it is tried again"; return 1; }
import json, sys
dest, cell, model, k, ready, runs, loads, topo, temp, tokens, requests_to = sys.argv[1:12]
runs = json.loads(runs)
warm = [r for r in runs if r.get("tokens")]      # the warm-up was apart
if not warm:
    print(f"   {cell}: the ring formed but no warm run produced a token")
    raise SystemExit(3)
try:
    topo = json.loads(topo)
except ValueError:
    topo = {}
nodes = topo.get("nodes") or {}
# exo's RingMemoryWeightedPartitioningStrategy, as it runs: by memory, largest
# first (ties by id, descending), each a share of the layers in proportion.
order = sorted(nodes.items(), key=lambda kv: (kv[1].get("memory", 0), kv[0]), reverse=True)
total = sum(v.get("memory", 0) for _, v in order) or 1
start, partition = 0.0, []
for nid, v in order:
    end = round(start + v.get("memory", 0) / total, 5)
    partition.append({"node": nid, "memory_mb": v.get("memory"), "chip": v.get("chip"), "start": start, "end": end})
    start = end
rates = sorted(r["tok_s"] for r in warm)
texts = {r["text"] for r in runs if r.get("tokens")}
short = [r for r in runs if r.get("tokens") and r.get("finish_reason") != "length"]
json.dump({
    "cell": cell, "model": model, "k": int(k), "allocation": "exo",
    "formed": True, "ready_s": int(ready), "temperature": float(temp),
    "system": "exo (ex-exo e4238f9, tinygrad fp16)",
    "requests_to": requests_to,
    "runs": runs,
    "tok_s_median": rates[len(rates) // 2],
    "deterministic": len(texts) <= 1 if float(temp) == 0 else None,
    "text": next(iter(texts), ""),
    # A run that ended on its end-of-turn token generated fewer than TOKENS.
    "runs_ended_early": len(short),
    "loads": json.loads(loads) if loads.strip() else [],
    "topology": nodes,
    "partition": partition,
    "stages": [{"node": p["node"], "share": round(p["end"] - p["start"], 5)} for p in partition],
}, open(dest, "w"), indent=1)
if short:
    print(f"   WARNING: {len(short)} run(s) ended before {tokens} tokens")
print("   wrote", dest)
PY
  add_circuit exo "$dest" "$cell"
}

# add_circuit <exo|petals> <session json> <cell>: each node's compute per
# decode step, from the timing its launcher logged, in the shape of Kafila's
# circuit (baseline_circuit.py), so utilisation and the bottleneck are read the
# same way for every system.
add_circuit() {
  local circuit
  circuit=$(python3 "$HERE/baseline_circuit.py" "$1" "$2" "$OUT/logs/$3"/*.steps.jsonl 2>/dev/null)
  python3 - "$2" "$circuit" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
c = json.loads(sys.argv[2]) if sys.argv[2].strip() else {}
d["circuit"] = c
json.dump(d, open(sys.argv[1], "w"), indent=1)
if c.get("stages"):
    k = len(c["stages"])
    util = c["compute_ms"] / (k * c["bottleneck_ms"]) if c.get("bottleneck_ms") else 0
    print(f"   pipeline util {100 * util:.0f}%, bottleneck {c['bottleneck_ms']:.1f}ms ({c['bottleneck_node']}), "
          f"compute {c['compute_ms']:.1f}ms of a {c['circuit_ms'] or 0:.1f}ms token over {k} stages")
else:
    print("   no step timing was logged, so this session has no utilisation or bottleneck")
PY
}

run_cell() {
  local model="$1" temp="$2"
  local cell; cell=$(cell_id "$model" "$temp")
  local dest="$OUT/$cell.json"
  [ -s "$dest" ] && { note "skip $cell (recorded)"; return 0; }
  local i try missing
  for try in $(seq 0 "$SESSION_RETRIES"); do
    missing=0
    for i in $(seq 1 "$SESSIONS"); do
      [ -n "$ONLY_SESSION" ] && [ "$i" != "$ONLY_SESSION" ] && continue
      [ -s "$OUT/${cell}_s$i.json" ] && continue
      [ "$try" -gt 0 ] && note "trying ${cell}_s$i again ($try of $SESSION_RETRIES)"
      run_session "$model" "$temp" "$i" || missing=$((missing + 1))
    done
    [ "$missing" -eq 0 ] && break
  done
  # A round of an interleaved run (ONLY_SESSION) leaves the others to come, so
  # what is missing is counted from the sessions on disk.
  missing=0
  for i in $(seq 1 "$SESSIONS"); do
    [ -s "$OUT/${cell}_s$i.json" ] || missing=$((missing + 1))
  done
  if [ "$missing" -gt 0 ]; then
    note "$cell: $missing of $SESSIONS sessions have no result; left unmerged for the next run"
    return 1
  fi
  python3 "$HERE/merge_sessions.py" "$dest" "$OUT" "$cell" "$SESSIONS" && \
    note "$cell: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s/%s sessions, %.2f tok/s" % (d.get("sessions_formed"), d.get("sessions_attempted"), d["tok_s_median"]))' "$dest")"
}

# A round of an interleaved run (ONLY_SESSION) keeps the provenance the first
# round wrote, and adds when this round started.
note_round() {
  [ -n "$ONLY_SESSION" ] && [ -s "$OUT/provenance.json" ] || return 1
  python3 - "$OUT/provenance.json" "$ONLY_SESSION" <<'PY'
import datetime, json, sys
p = json.load(open(sys.argv[1]))
p.setdefault("rounds", []).append({"session": int(sys.argv[2]),
    "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
json.dump(p, open(sys.argv[1], "w"), indent=1)
PY
}

write_provenance() {
  python3 - "$OUT/provenance.json" "$HERE" "$MODELS" "$SESSIONS" "$REPEATS" "$LOADS" "$TOKENS" "$TEMPERATURES" "$PROMPT" "${FLEET[@]}" <<'PY'
import datetime, json, subprocess, sys
out, here, models, sessions, repeats, loads, tokens, temps, prompt, *fleet = sys.argv[1:]
def rev(d):
    try:
        c = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain"], capture_output=True, text=True, timeout=10).stdout.strip()
        return {"commit": c or None, "clean": not dirty}
    except Exception as e:
        return {"commit": None, "error": str(e)}
json.dump({
    "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "system": "exo", "exo": {"repo": "exo-explore/ex-exo", "commit": "e4238f9",
                             "engine": "tinygrad", "weights": "fp16 (tinygrad casts bf16 on load)", "modifications": ["each node fetches only the tensors of its layers, by range (exo_seed.py)", "a node loads its layers once: exo started two concurrent loads on the node a request enters, which ran the 70B head out of memory (exo_timed.py)", "liveness limits (health check, gRPC keepalive timeout) 60 s in place of 5 s: nodes busy loading or compiling a 70B share were dropped and others loaded the wrong layers (exo_timed.py)"]},
    "harness": rev(here),
    "fleet": [dict(zip(("name", "ssh", "addr", "grpc", "api", "store", "env"), e.split(":", 6))) for e in fleet],
    "models": models.split(), "allocations": ["exo"],
    "sessions": int(sessions), "repeats": int(repeats),
    "loads": [int(x) for x in loads.split()], "tokens": int(tokens),
    "temperatures": [float(t) for t in temps.split()], "temperatures_raw": temps.split(),
    "prompt": prompt,
}, open(out, "w"), indent=1)
PY
  mkdir -p "$OUT/hosts"
  local e n
  for e in "${FLEET[@]}"; do
    n=$(field "$e" 1)
    run_on "$(field "$e" 2)" "echo '# uname'; uname -a; echo '# gpu'; (nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset|Metal'); echo '# exo'; cat $(field "$e" 6)/exo-version 2>/dev/null; $(env_of "$e")/bin/python -V 2>&1; $(env_of "$e")/bin/python -c 'import tinygrad, importlib.metadata as m; print(\"tinygrad\", m.version(\"tinygrad\"))' 2>/dev/null" \
      > "$OUT/hosts/$n.txt" 2>&1 || note "$n: could not read its facts"
  done
}

# The client and the peers file go to every machine that needs them.
PEERS="$(peers_json)"
for e in "${FLEET[@]}"; do
  ss=$(field "$e" 2); st=$(field "$e" 6)
  run_on "$ss" "mkdir -p $st /tmp/kafila-harness && cat > $st/peers.json" <<< "$PEERS" || { echo "cannot reach $(field "$e" 1)" >&2; exit 1; }
done
for e in "${FLEET[@]}"; do
  ss=$(field "$e" 2)
  if [ "$ss" = LOCAL ]; then mkdir -p /tmp/kafila-harness && cp "$HERE/exo_ask.py" "$HERE/exo_shards.py" "$HERE/exo_seed.py" "$HERE/exo_timed.py" /tmp/kafila-harness/
  else scp -q "${SSH_OPTS[@]}" "$HERE/exo_ask.py" "$HERE/exo_shards.py" "$HERE/exo_seed.py" "$HERE/exo_timed.py" "$ss:/tmp/kafila-harness/" || exit 1; fi
done

say "exo fleet"
for e in "${FLEET[@]}"; do printf '   %-10s %s at %s\n' "$(field "$e" 1)" "$(run_on "$(field "$e" 2)" hostname 2>/dev/null || echo unreachable)" "$(field "$e" 3)"; done
note "models: $MODELS   sessions: $SESSIONS   loads: $LOADS   tokens: $TOKENS   temperature: $TEMPERATURES"
note_round || write_provenance

for model in $MODELS; do
  for temp in $TEMPERATURES; do
    check_stop
    run_cell "$model" "$temp"
  done
done
stop_all
say "done"
