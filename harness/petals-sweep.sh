#!/usr/bin/env bash
# A private Petals swarm on the same fleet, measured as planner-sweep.sh measures Kafila.
#
#   PETALS_FLEET="name:ssh:announce:port:store[:env[:device]] ..." OUT=results-petals ./petals-sweep.sh
#
# The Petals baseline: a private Petals swarm,
# which restricts membership to its own bootstrap peers. Petals is main at
# 22afba6 (2.3.0.dev2, the last commit, August 2024), installed by
# petals-provision.sh; its last release (2.2.0, 2023) predates Llama 3.1.
#
# Petals decides its own placement: each server picks how many blocks its memory
# holds and which ones, to fill the swarm's gaps. Servers join one at a time, as
# they would in practice, so each sees the ones before it. Weights are fp16 with
# no quantization (--quant_type none): Petals would otherwise put a CUDA server
# in 4-bit NF4. Petals connects through libp2p, its own transport, which reaches
# a server at its announced address or through a relay where it is behind NAT;
# it needs no VPN.
#
# PETALS_FLEET lists the machines. The first bootstraps the swarm and runs the
# client, which holds the embeddings and output layer and drives every step:
#
#   name      how the machine appears in the results
#   ssh       an ssh host, or LOCAL for this machine
#   announce  the address the others reach it on (a public IP, or a Tailscale
#             address where Tailscale has a device); empty to let libp2p decide
#   port      the TCP port it serves on
#   store     where its weights, identity, logs go
#   env       the Python environment Petals is installed in (default /root/petals-env)
#   device    cuda (default), or mps on a Mac; the first device of that kind is used
#
# TAILNET_PROXY (such as http://localhost:1055) is for containers on a tailnet
# in userspace, which reach it only through tailscaled's HTTP proxy and which
# libp2p cannot use. Then announce is each machine's tailnet address, every
# machine needs a port of its own, each announces a loopback address on that
# port, and petals_forward.py on every other machine carries the port to it
# through the proxy: the tailnet exo runs over, with Petals unchanged.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/results-petals}"
[ -n "${PETALS_FLEET:-}" ] || { echo "PETALS_FLEET is required: \"name:ssh:announce:port:store[:env[:device]] ...\", the bootstrap and client first" >&2; exit 2; }
read -r -a FLEET <<< "$PETALS_FLEET"

# Model as a name in the results and the repository Petals loads. The unsloth
# releases are the ungated copies of Meta's bf16 weights that exo loads too.
MODELS="${MODELS:-llama-3.3-70b=unsloth/Llama-3.3-70B-Instruct}"
SESSIONS="${SESSIONS:-5}"
# ONLY_SESSION=i runs session i of every cell and no other, and merges a cell
# once all SESSIONS have a result. rounds.sh uses it to interleave systems:
# session 1 of Kafila, exo and Petals, then session 2 of each.
ONLY_SESSION="${ONLY_SESSION:-}"
REPEATS="${REPEATS:-5}"
LOADS="${LOADS:-1 4}"
TOKENS="${TOKENS:-64}"
TEMPERATURES="${TEMPERATURES:-0}"
PROMPT="${PROMPT:-Write a detailed history of the Roman Empire, from its founding to its fall.}"
SESSION_RETRIES="${SESSION_RETRIES:-1}"
# The first machine runs the client beside its server, and the client holds
# the embeddings and the output layer (about 3.9 GiB for Llama-3.3-70B in
# fp16). A Petals server left to itself fills its GPU, leaving no room for
# them, and its log says to pass a lesser --num_blocks to leave memory free.
# HEAD_NUM_BLOCKS is that number, for the first machine's server only; empty
# lets it choose.
HEAD_NUM_BLOCKS="${HEAD_NUM_BLOCKS:-}"
JOIN_TIMEOUT="${JOIN_TIMEOUT:-5400}"      # per server: its first start fetches its blocks
CLIENT_TIMEOUT="${CLIENT_TIMEOUT:-3600}"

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
env_of() { local e; e=$(field "$1" 6); echo "${e:-/root/petals-env}"; }
dev_of() { local d; d=$(field "$1" 7); echo "${d:-cuda}:0"; }

HEAD="${FLEET[0]}"
HSSH=$(field "$HEAD" 2)
TAILNET_PROXY="${TAILNET_PROXY:-}"
if [ -n "$TAILNET_PROXY" ]; then
  ports=$(for e in "${FLEET[@]}"; do field "$e" 4; done)
  [ "$(echo "$ports" | sort -u | wc -l)" -eq "${#FLEET[@]}" ] || { echo "with TAILNET_PROXY every machine needs a port of its own" >&2; exit 2; }
  for e in "${FLEET[@]}"; do [ -n "$(field "$e" 3)" ] || { echo "with TAILNET_PROXY, $(field "$e" 1) needs its tailnet address as announce" >&2; exit 2; }; done
fi

stop_all() {
  local e
  for e in "${FLEET[@]}"; do
    run_on "$(field "$e" 2)" "pkill -f 'petals.cli.run_[s]erver' 2>/dev/null; pkill -f 'petals_as[k].py' 2>/dev/null; pkill -f 'petals_forwar[d].py' 2>/dev/null; pkill -f 'petals_time[d].py' 2>/dev/null; true" >/dev/null 2>&1 || true
  done
  sleep 3
}
trap 'echo; echo interrupted; stop_all; exit 130' INT TERM
check_stop() {
  if [ -e "$OUT/STOP" ]; then say "stopping: $(cat "$OUT/STOP" 2>/dev/null)"; stop_all; exit 3; fi
}

cell_id() {
  local id="${1}_k${#FLEET[@]}_petals"
  case "$2" in 0|0.0|"") ;; *) id="${id}_t$2" ;; esac
  echo "$id"
}

start_server() { # start_server <entry> <repo> <tag> [initial peer]
  local e="$1" repo="$2" tag="$3" peer="${4:-}" n ss ann port st swarm announce
  n=$(field "$e" 1); ss=$(field "$e" 2); ann=$(field "$e" 3); port=$(field "$e" 4); st=$(field "$e" 5)
  swarm="--new_swarm"; [ -n "$peer" ] && swarm="--initial_peers $peer"
  announce=""; [ -n "$ann" ] && announce="--announce_maddrs /ip4/$ann/tcp/$port"
  local blocks=""; [ "$e" = "$HEAD" ] && [ -n "$HEAD_NUM_BLOCKS" ] && blocks="--num_blocks $HEAD_NUM_BLOCKS"
  [ -n "$TAILNET_PROXY" ] && announce="--announce_maddrs /ip4/127.0.0.1/tcp/$port"
  # ';' and not '&&': a backgrounded '&&' list keeps the ssh channel open
  # for as long as the server runs, and its pid is the subshell's.
  run_on "$ss" "mkdir -p $st/log; cd $st || exit 1; rm -f $st/log/$tag-$n.steps.jsonl; \
    nohup env HF_HOME=$st/hf PETALS_STEP_LOG=$st/log/$tag-$n.steps.jsonl PETALS_NODE=$n \
    $(env_of "$e")/bin/python /tmp/kafila-harness/petals_timed.py $repo \
    $swarm --host_maddrs /ip4/0.0.0.0/tcp/$port $announce --identity_path $st/identity.key \
    --torch_dtype float16 --quant_type none --device $(dev_of "$e") --cache_dir $st/cache $blocks \
    > $st/log/$tag-$n.log 2>&1 < /dev/null & echo \$! > $st/server.pid" >/dev/null 2>&1
}

# start_forwarders <tag>: with TAILNET_PROXY, each machine carries every other
# machine's port to that machine's tailnet address.
start_forwarders() {
  [ -n "$TAILNET_PROXY" ] || return 0
  local tag="$1" e o specs
  for e in "${FLEET[@]}"; do
    specs=""
    for o in "${FLEET[@]}"; do
      [ "$o" = "$e" ] || specs="$specs $(field "$o" 4):$(field "$o" 3):$(field "$o" 4)"
    done
    # ';' and not '&&': a backgrounded '&&' list keeps the ssh channel open.
    run_on "$(field "$e" 2)" "mkdir -p $(field "$e" 5)/log; nohup python3 -I /tmp/kafila-harness/petals_forward.py $TAILNET_PROXY$specs \
      > $(field "$e" 5)/log/$tag-forward-$(field "$e" 1).log 2>&1 < /dev/null &" >/dev/null 2>&1
  done
  sleep 2
}

# wait_started <entry> <tag>: the server logged Started, or died, or timed out.
wait_started() {
  local e="$1" tag="$2" n ss st t0
  n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 5)
  t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt "$JOIN_TIMEOUT" ]; do
    run_on "$ss" "grep -qa '\[INFO\] Started' $st/log/$tag-$n.log 2>/dev/null" && return 0
    # This server's own process: several may share a machine, and a test runs
    # them all on one.
    if [ "$(run_on "$ss" "kill -0 \$(cat $st/server.pid 2>/dev/null) 2>/dev/null && echo alive || echo dead" 2>/dev/null)" = dead ]; then
      note "$n: the server exited: $(run_on "$ss" "grep -a 'Error' $st/log/$tag-$n.log | tail -1" 2>/dev/null | cut -c1-160)"
      return 1
    fi
    sleep 10
  done
  note "$n: not started after ${JOIN_TIMEOUT}s"; return 1
}

# blocks prints, per server, the blocks it loaded: "name:a,b,c".
blocks() {
  local tag="$1" e n ss st
  for e in "${FLEET[@]}"; do
    n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 5)
    echo "$n:$(run_on "$ss" "grep -ao 'Loaded [^ ]* block [0-9]*' $st/log/$tag-$n.log 2>/dev/null | awk '{print \$4}' | sort -n | uniq | paste -sd, -" 2>/dev/null)"
  done
}

keep_logs() {
  local tag="$1" e n ss st
  mkdir -p "$OUT/logs/$tag"
  for e in "${FLEET[@]}"; do
    n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 5)
    run_on "$ss" "cat $st/log/$tag-$n.log 2>/dev/null" > "$OUT/logs/$tag/$n.log" 2>/dev/null
    run_on "$ss" "cat $st/log/$tag-$n.steps.jsonl 2>/dev/null" > "$OUT/logs/$tag/$n.steps.jsonl" 2>/dev/null
    [ -n "$TAILNET_PROXY" ] && run_on "$ss" "cat $st/log/$tag-forward-$n.log 2>/dev/null" > "$OUT/logs/$tag/forward-$n.log" 2>/dev/null
  done
}

run_session() {
  local name="$1" repo="$2" temp="$3" idx="$4"
  local cell; cell="$(cell_id "$name" "$temp")_s$idx"
  local dest="$OUT/$cell.json"
  [ -s "$dest" ] && { note "skip $cell (recorded)"; return 0; }
  check_stop
  say "$cell"
  stop_all

  local t0; t0=$(date +%s)
  start_forwarders "$cell"
  start_server "$HEAD" "$repo" "$cell"
  local maddr="" hn hst hport hann
  hn=$(field "$HEAD" 1); hst=$(field "$HEAD" 5); hport=$(field "$HEAD" 4); hann=$(field "$HEAD" 3)
  local i
  for i in $(seq 1 90); do
    maddr=$(run_on "$HSSH" "grep -ao '/ip4/[0-9.]*/tcp/$hport/p2p/[A-Za-z0-9]*' $hst/log/$cell-$hn.log | grep -v '/ip4/127\.' | head -1" 2>/dev/null)
    [ -z "$maddr" ] && maddr=$(run_on "$HSSH" "grep -ao '/ip4/[0-9.]*/tcp/$hport/p2p/[A-Za-z0-9]*' $hst/log/$cell-$hn.log | head -1" 2>/dev/null)
    [ -n "$maddr" ] && break
    sleep 2
  done
  [ -n "$maddr" ] || { note "the bootstrap printed no address; not recorded, so it is tried again"; keep_logs "$cell"; return 1; }
  # Others reach the bootstrap at its announced address where one was given.
  [ -n "$hann" ] && maddr="/ip4/$hann/tcp/$hport/p2p/${maddr##*/p2p/}"
  [ -n "$TAILNET_PROXY" ] && maddr="/ip4/127.0.0.1/tcp/$hport/p2p/${maddr##*/p2p/}"
  note "swarm $maddr"
  wait_started "$HEAD" "$cell" || { keep_logs "$cell"; return 1; }

  # Each server joining is given every server already up as an initial peer,
  # not only the bootstrap: hivemind's DHT gives a bootstrap ping 3 s
  # (wait_timeout), and a fresh connection to the bootstrap over a long relayed
  # path (the 3090b in eu-west to the A6000 in us-west by way of the Melbourne
  # relay) took longer, so the 3090b could not join; it needs only one of them
  # to answer. Placement, routing and serving are Petals' own.
  local e peers="$maddr" pm pport pst
  for e in "${FLEET[@]:1}"; do
    start_server "$e" "$repo" "$cell" "$peers"
    wait_started "$e" "$cell" || { note "not recorded, so it is tried again"; keep_logs "$cell"; return 1; }
    pport=$(field "$e" 4); pst=$(field "$e" 5)
    pm=$(run_on "$(field "$e" 2)" "grep -ao '/ip4/[0-9.]*/tcp/$pport/p2p/[A-Za-z0-9]*' $pst/log/$cell-$(field "$e" 1).log | head -1" 2>/dev/null < /dev/null)
    if [ -n "$pm" ]; then
      [ -n "$TAILNET_PROXY" ] && pm="/ip4/127.0.0.1/tcp/$pport/p2p/${pm##*/p2p/}"
      [ -z "$TAILNET_PROXY" ] && [ -n "$(field "$e" 3)" ] && pm="/ip4/$(field "$e" 3)/tcp/$pport/p2p/${pm##*/p2p/}"
      peers="$peers $pm"
    fi
    note "$(field "$e" 1) serves blocks $(blocks "$cell" | grep "^$(field "$e" 1):" | cut -d: -f2)"
  done
  local ready=$(( $(date +%s) - t0 ))
  note "swarm formed in ${ready}s"

  # The client: warm-up, REPEATS in turn, each of LOADS at once, in one process.
  local res
  res=$(run_on "$HSSH" "cd $hst && HF_HOME=$hst/hf RUN_CAP_S=${RUN_CAP_S:-} timeout $CLIENT_TIMEOUT $(env_of "$HEAD")/bin/python -I /tmp/kafila-harness/petals_ask.py '$maddr' '$repo' $TOKENS '$PROMPT' $temp $(dev_of "$HEAD") $REPEATS '$LOADS' 2> $hst/log/$cell-client.err" 2>/dev/null)
  local placement; placement=$(blocks "$cell")
  keep_logs "$cell"
  run_on "$HSSH" "cat $hst/log/$cell-client.err 2>/dev/null" > "$OUT/logs/$cell/client.err" 2>/dev/null

  python3 - "$dest" "$cell" "$name" "$repo" "${#FLEET[@]}" "$ready" "$res" "$temp" "$TOKENS" "$placement" <<'PY' || { note "not recorded, so it is tried again"; return 1; }
import json, sys
dest, cell, name, repo, k, ready, res, temp, tokens, placement = sys.argv[1:11]
try:
    res = json.loads(res)
except ValueError:
    print(f"   {cell}: the client printed no result")
    raise SystemExit(3)
if not res.get("warm", {}).get("tokens"):
    print(f"   {cell}: the warm-up produced nothing ({res.get('warm', {}).get('error')})")
    raise SystemExit(3)
runs = res.get("runs") or []
warm = [r for r in runs if r.get("tokens")]
if not warm:
    print(f"   {cell}: the swarm formed but no run produced a token")
    raise SystemExit(3)
served = {}
for line in placement.splitlines():
    n, _, b = line.partition(":")
    served[n] = [int(x) for x in b.split(",") if x]
rates = sorted(r["tok_s"] for r in warm)
texts = {r["text"] for r in runs if r.get("tokens")}
json.dump({
    "cell": cell, "model": name, "repo": repo, "k": int(k), "allocation": "petals",
    "formed": True, "ready_s": int(ready), "temperature": float(temp),
    "system": "petals (main 22afba6, fp16, no quantization)",
    "warm": res["warm"], "runs": runs,
    "tok_s_median": rates[len(rates) // 2],
    "deterministic": len(texts) <= 1 if float(temp) == 0 else None,
    "text": next(iter(texts), ""),
    "loads": res.get("loads") or [],
    # Which blocks each server chose to hold. Petals lets servers overlap, so
    # this is placement, not a partition.
    "placement": served,
    "stages": [{"node": n, "blocks": len(b)} for n, b in served.items() if b],
}, open(dest, "w"), indent=1)
for r in runs:
    print(f"     run: {r['tok_s']:.1f} tok/s, {r['tokens']} tokens, ttft {r['ttft_s']}s")
for b in res.get("loads") or []:
    print(f"     load {b['concurrency']}: {b['aggregate_tok_s']:.2f} aggregate tok/s from {b['clients_ok']} client(s)")
print("   wrote", dest)
PY
  add_circuit petals "$dest" "$cell"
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
  local name="$1" repo="$2" temp="$3"
  local cell; cell=$(cell_id "$name" "$temp")
  local dest="$OUT/$cell.json"
  [ -s "$dest" ] && { note "skip $cell (recorded)"; return 0; }
  local i try missing
  for try in $(seq 0 "$SESSION_RETRIES"); do
    missing=0
    for i in $(seq 1 "$SESSIONS"); do
      [ -n "$ONLY_SESSION" ] && [ "$i" != "$ONLY_SESSION" ] && continue
      [ -s "$OUT/${cell}_s$i.json" ] && continue
      [ "$try" -gt 0 ] && note "trying ${cell}_s$i again ($try of $SESSION_RETRIES)"
      run_session "$name" "$repo" "$temp" "$i" || missing=$((missing + 1))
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
    "system": "petals",
    "head_num_blocks": int(__import__("os").environ["HEAD_NUM_BLOCKS"]) if __import__("os").environ.get("HEAD_NUM_BLOCKS") else None,
    "petals": {"repo": "bigscience-workshop/petals", "commit": "22afba6", "torch": "2.7.1",
               "weights": "fp16, --quant_type none", "placement": "Petals' own"},
    "transport": ("libp2p over the tailnet, through tailscaled's proxy (petals_forward.py)"
                  if __import__("os").environ.get("TAILNET_PROXY") else "libp2p"),
    "harness": rev(here),
    "fleet": [dict(zip(("name", "ssh", "announce", "port", "store", "env", "device"), e.split(":", 6))) for e in fleet],
    "models": [m.split("=")[0] for m in models.split()], "repos": dict(m.split("=", 1) for m in models.split()),
    "allocations": ["petals"],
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
    run_on "$(field "$e" 2)" "echo '# uname'; uname -a; echo '# gpu'; (nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset|Metal'); echo '# petals'; $(env_of "$e")/bin/python -c 'import importlib.metadata as m; print(*(f\"{p} {m.version(p)}\" for p in (\"petals\", \"torch\", \"transformers\", \"hivemind\")))' 2>/dev/null" \
      > "$OUT/hosts/$n.txt" 2>&1 || note "$n: could not read its facts"
  done
}

for e in "${FLEET[@]}"; do
  h=$(field "$e" 2)
  if [ "$h" = LOCAL ]; then mkdir -p /tmp/kafila-harness && cp "$HERE/petals_ask.py" "$HERE/petals_forward.py" "$HERE/petals_timed.py" /tmp/kafila-harness/
  else run_on "$h" "mkdir -p /tmp/kafila-harness" && scp -q "${SSH_OPTS[@]}" "$HERE/petals_ask.py" "$HERE/petals_forward.py" "$HERE/petals_timed.py" "$h:/tmp/kafila-harness/" || exit 1; fi
done

say "petals fleet"
for e in "${FLEET[@]}"; do printf '   %-10s %s  %s\n' "$(field "$e" 1)" "$(run_on "$(field "$e" 2)" hostname 2>/dev/null || echo unreachable)" "$(dev_of "$e")"; done
note "models: $MODELS   sessions: $SESSIONS   loads: $LOADS   tokens: $TOKENS   temperature: $TEMPERATURES"
note_round || write_provenance

for m in $MODELS; do
  for temp in $TEMPERATURES; do
    check_stop
    run_cell "${m%%=*}" "${m#*=}" "$temp"
  done
done
stop_all
say "done"
