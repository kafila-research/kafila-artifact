#!/usr/bin/env bash
# The planner experiments, run across the rented fleet.
#
#   RV=host:port FLEET_SPEC="..." ./planner-sweep.sh
#   RV=... FLEET_SPEC="..." MODELS=gemma-4-31b ALLOCS="planner even" ./planner-sweep.sh
#
# RV and FLEET_SPEC are required: the rendezvous and the machines change with
# every rental, and a default that names the last fleet runs against boxes
# that no longer exist. See FLEET_SPEC below for the format.
#
# One cell is (model, k, allocation). Each writes results/<cell>.json and is
# skipped if already written, so an interrupted sweep resumes by being run
# again rather than starting over -- which on a rented fleet is the difference
# between losing minutes and losing the session.
#
# Every cell uses the whole testbed. Varying the member count instead would
# confound two things: the fleet is split across two continents, so going from
# two members to three is not "one more machine" but "the ring now crosses the
# Pacific". A six-fold slowdown measured that way says nothing about member
# count, and the emulation already covers ring size properly (M13, k=2..20) on
# a network where the only variable is k.
#
# Holding the fleet fixed also stops the shard ranges moving between cells,
# which is what made every cell refetch and what made members finish minutes
# apart -- the condition that broke ring formation.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/results}"
# The rendezvous every node meets at, as host:port. Required.
#
# Run one with rendezvous-deploy.sh. The paper's runs used a rendezvous in
# Melbourne. There is no default, so a sweep always records where it met.
RV="${RV:-}"
[ -n "$RV" ] || { echo "RV is required: the rendezvous as host:port" >&2; exit 2; }
# Ordered small to large, so the first
# cells of the run are the cheapest to lose.
MODELS="${MODELS:-gemma-4-31b llama-3.3-70b devstral-2-123b}"
# Planner in the middle, not first.
#
# Prefetch runs one session per allocation in this order, and the first one pays
# for every byte: it fetches into an empty store while the rest arrive at one
# that is already warm. On the five-machine US fleet that cold pass was minutes
# long, and the allocation that ran it was the one whose result the paper turns
# on. Whatever goes wrong during a long fetch -- a dropped connection, a node
# that stalls -- lands on whichever allocation is first, so first should not be
# the planner. The baselines warm the store, the planner is measured on the same
# warm store they were, and no allocation is privileged by its position.
#
# What each name runs is alloc_flags below. The baselines are even, memory,
# bandwidth and single; all is the planner with every machine in the ring (the
# membership control); pinned, counted and unprobed are the head, ordering and
# probing controls; pipeedge plans from profiles (PROFILES, or profile_fleet);
# nodraft, depth<N> and serial are the
# speculation controls and need DRAFTER.
ALLOCS="${ALLOCS:-even memory bandwidth planner all single}"
CONCURRENCY="${CONCURRENCY:-4}"   # what the session tells the planner to reserve for
# How long a prompt the plan must serve. Cache is reserved per block per
# request, so this multiplies with CONCURRENCY and can claim more of a fleet
# than the weights do: at the model's declared 40960 maximum, reserved four
# times over, these five machines could hold 55 of qwen3-32b's 64 blocks and
# the model would not load at all. Empty means the model's own maximum, which
# is what qwen3-8b and qwen3-14b were measured at.
#
# Always given. The default had been the model's own maximum, which for
# Llama-3.3-70B is 131072 tokens: reserved for four requests on every block,
# that cache alone outweighs the weights on most fleets.
CONTEXT="${CONTEXT:-8192}"
LOADS="${LOADS:-1 4}"             # requests in flight, measured on every allocation
TOKENS="${TOKENS:-64}"
REPEATS="${REPEATS:-5}"           # prompts per session; decode variance

# Independent sessions per cell.
#
# REPEATS re-runs the prompt inside one session, which re-times one set of
# links: the edges are punched when the ring forms and kept for its life. So
# five repeats say how much decode varies and nothing about how much the network
# varies, and the network is 64 to 78 per cent of circuit time on this fleet.
#
# Measured, it is the larger term by far. The same allocation, same machines,
# same division of blocks, in two consecutive runs: in-flight 40.4 ms then 71.5,
# throughput 15.19 then 8.97 tokens a second. Compute moved under 3 per cent
# across the same pair. One session per allocation cannot tell that apart from
# one allocation being better than another, and it did not -- ranking the five
# allocations on one draw each gave two orderings from two runs that agreed on
# nothing.
#
# So each cell is several sessions, each forming its own ring and drawing its
# own edges, reported as a median with the spread beside it. It costs fleet time
# in proportion, which is the price of a comparison that means something.
# Prefetch is unaffected: it runs once per model, not once per session.
SESSIONS="${SESSIONS:-5}"
# ONLY_SESSION=i runs session i of every cell and no other, and merges a cell
# once all SESSIONS have a result. rounds.sh uses it to interleave systems:
# session 1 of Kafila, exo and Petals, then session 2 of each.
ONLY_SESSION="${ONLY_SESSION:-}"
# 1 runs the first session of every allocation, then the second of every one,
# so a network that drifts over the afternoon does not favour whichever
# allocation ran first (run_interleaved); 0 runs each cell's sessions back to
# back.
INTERLEAVE="${INTERLEAVE:-1}"
# The free disk each store should have before a sweep starts, in GB. A machine
# with less is warned about, not refused: the fetch itself refuses a shard the
# store cannot hold, with the figures, before it downloads anything.
MIN_FREE_GB="${MIN_FREE_GB:-100}"
# The same request the baselines send. Where TEMPLATE_REPOS names a model's
# Hugging Face repository, the prompt goes through that model's chat template
# first (chat_prompt.py, run with TEMPLATE_PYTHON, which needs transformers), as
# exo's API and the Petals client do, so all three prefill the same tokens. A
# model with no entry is sent the prompt as it is, and provenance says so.
PROMPT="${PROMPT:-Write a detailed history of the Roman Empire, from its founding to its fall.}"
TEMPLATE_REPOS="${TEMPLATE_REPOS:-llama-3.2-1b=unsloth/Llama-3.2-1B-Instruct llama-3.3-70b=unsloth/Llama-3.3-70B-Instruct}"
TEMPLATE_PYTHON="${TEMPLATE_PYTHON:-python3}"
MODEL_NAME=""   # the model the cell running now asks for (prompt_arg)

# Sampling temperatures, each its own set of cells. 0 is greedy, and the only
# setting at which a run's text can be checked against another's; a cell at any
# other temperature is named with it (_t0.7). SEED fixes the sampler.
TEMPERATURES="${TEMPERATURES:-0}"
SEED="${SEED:-7}"

# The head's drafter, for every cell: a catalogue name or auto. Empty means no
# speculation. HOST_FLAGS adds anything else the host should be started with,
# such as --kv-residency, and is recorded with the results.
DRAFTER="${DRAFTER:-}"
HOST_FLAGS="${HOST_FLAGS:-}"
# Flags for one machine in every cell, "name=--flag=value,--other=value ..."
# (machine_flags), recorded with the results.
MACHINE_FLAGS="${MACHINE_FLAGS:-}"

# Per-machine profiled costs for the pipeedge allocation:
# "name=block_us:head_us name=block_us:head_us", the same for every model.
# Left empty, every machine is profiled for each model when the sweep starts
# (profile_fleet), as PipeEdge profiles every layer on every device before it
# plans. A pipeedge cell is skipped, not attempted, unless every machine has a
# profile for its model.
PROFILES="${PROFILES:-}"

# How many times a session that failed for a reason that may not recur (a host
# that never opened, a ring that never formed, an answer with no tokens) is
# tried again before its cell is left unrecorded for the next run.
SESSION_RETRIES="${SESSION_RETRIES:-1}"

mkdir -p "$OUT"

# Everything the sweep prints also goes to OUT/sweep.log, where dashboard.py
# and watch-sweep.sh read it, whatever the terminal did with it.
exec > >(tee -a "$OUT/sweep.log") 2>&1

# Where the Mac keeps its shards. Outside the repository, deliberately.
#
# This was $HERE/../../.sweep-mac -- the working tree -- so the harness wrote a
# model store into the checkout. Nothing ignored it and a broad git add
# committed 3.2 GB of weights under a message about deleting one empty test
# file. Ignoring it treats the symptom: a harness that writes gigabytes into a
# checkout will have them committed eventually, by someone in a hurry.
MAC_STORE="${MAC_STORE:-$HOME/.kafila-sweep}"

# The machines, in order: the host first. Required.
#
#   FLEET_SPEC="name:ssh:serve:ring:store[:layout] ..."
#
#   name    how the machine appears in the session and in the results
#   ssh     an ssh host, or LOCAL for this machine
#   serve   the port it serves on; ring, the port it takes ring frames on
#   store   where its model store, logs, traces and records go
#   layout  how kafila is installed there:
#             bundle        /root/kafila from bundle.sh (the default)
#             bundle=DIR    a bundle unpacked at DIR
#             tree=DIR      a development tree at DIR, binary at DIR/kafila
#
# The layout is said, not guessed from the name. It was a list of name globs,
# and twice a new machine fell through it: the node started without
# LD_LIBRARY_PATH, formed a ring, and only then died on dlopen.
#
# The fleet changes with every rental, so there is no default to fall back on.
[ -n "${FLEET_SPEC:-}" ] || { echo "FLEET_SPEC is required: \"name:ssh:serve:ring:store[:layout] ...\", host first" >&2; exit 2; }
read -r -a FLEET <<< "$FLEET_SPEC"

# Provenance, written once per sweep beside the cells.
#
# A results directory that does not say which code produced it, against which
# rendezvous, on which machines, is a directory whose numbers cannot be
# defended six weeks later. This is the smallest thing that fixes that, and it
# costs one file.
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
  local kafila="${KAFILA:-$HERE/../kafila}"
  python3 - "$OUT/provenance.json" "$kafila" "$HERE" "$RV" "$MODELS" "$ALLOCS" \
    "$CONCURRENCY" "${CONTEXT:-}" "$LOADS" "$TOKENS" "$REPEATS" "$PROMPT" \
    "$(printf '%s\n' "${FLEET[@]}")" "$SESSIONS" "$TEMPERATURES" "$SEED" "$DRAFTER" "$HOST_FLAGS" "$PROFILES" "$MACHINE_FLAGS" <<'PY'
import json, subprocess, sys, datetime
out, kafila, here, rv, models, allocs, conc, ctx, loads, tokens, repeats, prompt, fleet, sessions, temps, seed, drafter, host_flags, profiles, machine_flags = sys.argv[1:21]
def rev(d):
    try:
        r = subprocess.run(["git","-C",d,"rev-parse","HEAD"],capture_output=True,text=True,timeout=10)
        dirty = subprocess.run(["git","-C",d,"status","--porcelain"],capture_output=True,text=True,timeout=10)
        return {"commit": r.stdout.strip() or None, "clean": not dirty.stdout.strip()}
    except Exception as e:
        return {"commit": None, "error": str(e)}
json.dump({
    "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "product": rev(kafila), "harness": rev(here),
    "rendezvous": rv,
    "fleet": [dict(zip(("name","ssh","serve","ring","store","layout"), l.split(":", 5)))
              for l in fleet.splitlines() if l.strip()],
    "models": models.split(), "allocations": allocs.split(),
    "concurrency": int(conc), "context": int(ctx) if ctx else None,
    "loads": [int(x) for x in loads.split()],
    "tokens": int(tokens), "repeats": int(repeats), "prompt": prompt,
    # Repeats are prompts inside one session and share its edges; sessions are
    # independent rings. Only the second samples the network, which is most of
    # circuit time here, so a result without this number cannot be read.
    "sessions": int(sessions),
    "temperatures": [float(t) for t in temps.split()], "seed": int(seed),
    # As given, since a cell is named with the temperature as written (_t0.7).
    "temperatures_raw": temps.split(),
    "drafter": drafter or None, "host_flags": host_flags or None,
    "profiles": profiles or None,
    "machine_flags": {e.split("=", 1)[0]: e.split("=", 1)[1].split(",") for e in machine_flags.split() if "=" in e} or None,
    # Precision is not written here. Each node's record carries the checkpoint
    # it served (repository, pinned revision, stored dtype, quantization) and
    # the build, flags and runtime it ran with, under records/<cell>/<node>/.
    # This said "bf16, unquantized" for every model, which an 8-bit Devstral 2
    # would have made false.
}, open(out,"w"), indent=1)
PY
  note "provenance -> $OUT/provenance.json"

  # Each machine as it was when the sweep started: kernel, GPU, driver, the
  # kafila build it will run, and the disk its store has. The records say what
  # each run used; this says what each machine was.
  mkdir -p "$OUT/hosts"
  local entry n ss
  for entry in "${FLEET[@]}"; do
    n=$(field "$entry" 1); ss=$(field "$entry" 2)
    run_on "$ss" "echo '# uname'; uname -a; echo '# gpu'; (nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset|Metal' ); echo '# kafila'; $(bin_for "$n") --version 2>&1 | head -2; cat $(root_for "$n")/VERSION 2>/dev/null; echo '# disk'; st=$(field "$entry" 5); while [ ! -e \"\$st\" ] && [ \"\$st\" != / ]; do st=\$(dirname \"\$st\"); done; df -h \"\$st\" 2>/dev/null | tail -1" \
      > "$OUT/hosts/$n.txt" 2>&1 || note "$n: could not read its facts"
  done
  note "host facts -> $OUT/hosts/"
}

say()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
note() { printf '   %s\n' "$*"; }

field() { echo "$1" | cut -d: -f"$2"; }

# run_on <ssh-host> <command...>  -- LOCAL means this machine.
#
# ssh gives up on a host that does not answer within ConnectTimeout, and on a
# connection that stops answering after ServerAlive misses. Without them one
# box that went away hung every loop that asked it anything, for as long as TCP
# took to notice.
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

# check_stop ends the sweep cleanly where the budget watchdog (budget-watch.sh)
# or a person has asked it to, between sessions rather than in one.
check_stop() {
  if [ -e "$OUT/STOP" ]; then
    say "stopping: $(cat "$OUT/STOP" 2>/dev/null)"
    stop_all
    exit 3
  fi
}

# detach is how a node is started so it outlives the shell that launched it.
#
# setsid is Linux-only. On macOS the command is simply absent, so the launch
# fails and that node never joins -- while every other member sits waiting for
# it, which reads as a session that will not form rather than as a missing
# program. nohup alone is enough there: the shell that starts it exits
# immediately either way. Which one applies is decided on the machine itself,
# so a Mac reached over ssh is started as the local one is.
detach() {
  case "$1" in
    LOCAL) echo "nohup" ;;
    *)     echo "\$(command -v setsid) nohup" ;;
  esac
}

# entry_for is a machine's FLEET_SPEC entry, by name.
entry_for() {
  local e
  for e in "${FLEET[@]}"; do
    [ "$(field "$e" 1)" = "$1" ] && { echo "$e"; return; }
  done
}

# layout_of is a machine's layout, "bundle" where none was given.
layout_of() {
  local l
  l=$(entry_for "$1" | cut -d: -f6-)
  echo "${l:-bundle}"
}

# root_for is where kafila is installed on a machine: the bundle's directory,
# or the development tree.
root_for() {
  case "$(layout_of "$1")" in
    bundle)    echo "/root/kafila" ;;
    bundle=*)  local l; l=$(layout_of "$1"); echo "${l#bundle=}" ;;
    tree=*)    local l; l=$(layout_of "$1"); echo "${l#tree=}" ;;
    *)         echo "unknown layout for $1: $(layout_of "$1")" >&2; echo "/nonexistent" ;;
  esac
}

# Environment every node needs. LD_LIBRARY_PATH matters on a bundle because
# cuDNN dlopens its own engines by name and the loader reads that once, at
# exec; CUDNN_SDPA off so every machine computes attention the same way.
env_for() {
  case "$(layout_of "$1")" in
    bundle*) echo "LD_LIBRARY_PATH=$(root_for "$1")/lib/ollama/mlx_cuda_v13 MLX_CUDA_USE_CUDNN_SDPA=0" ;;
    *)       echo "MLX_CUDA_USE_CUDNN_SDPA=0" ;;
  esac
}

# Where to run from. The library search walks up from the working directory for
# a development tree, which keeps MLX under build/lib/ollama, so starting
# somewhere else sends it looking in the root of the filesystem and it reports
# MLX as unavailable. A bundle finds its libraries beside the binary.
dir_for() { root_for "$1"; }

bin_for() {
  case "$(layout_of "$1")" in
    tree=*) echo "$(root_for "$1")/kafila" ;;
    *)      echo "$(root_for "$1")/bin/kafila" ;;
  esac
}

# alloc_flags is what the host is started with for an allocation, after DRAFTER
# and HOST_FLAGS. It fails for a name it does not know.
alloc_flags() {
  local f=""
  case "$1" in
    planner)   f="" ;;                       # membership auto, the CLI default
    all)       f="--membership all" ;;
    even|memory|bandwidth|single|pipeedge) f="--baseline $1" ;;
    pinned)    f="--pin-head" ;;
    counted)   f="--count-relays" ;;
    unprobed)  f="--probe-pairs off" ;;
    serial)    f="--predraft off" ;;
    depth[0-9]*) f="--draft-depth ${1#depth}" ;;
    # The planner as it is, with no drafter: the control for what speculation
    # is worth, beside cells that draft with DRAFTER in the same sweep.
    nodraft)   echo "$HOST_FLAGS"; return 0 ;;
    *) return 1 ;;
  esac
  echo "${DRAFTER:+--drafter $DRAFTER} $HOST_FLAGS $f"
}

# member_flags is what every node, host included, adds for an allocation: its
# profiled costs under pipeedge, and whatever MACHINE_FLAGS gives that machine.
member_flags() {
  echo "$(profile_flags "$1" "$2") $(machine_flags "$2")"
}

# machine_flags is what MACHINE_FLAGS gives one machine, in every cell:
# "name=--flag=value,--other=value ...". The Mac is a personal machine in use
# while it serves, and offering a session all of its memory pushed everything
# else it runs into swap, until its stage took 14 seconds a token instead of
# 75 ms; MACHINE_FLAGS="mac=--share=balanced" offers three quarters instead.
machine_flags() {
  local e
  for e in $MACHINE_FLAGS; do
    [ "${e%%=*}" = "$1" ] && { echo "${e#*=}" | tr ',' ' '; return 0; }
  done
  return 0
}

# profile_flags is a machine's profiled costs under pipeedge, and nothing
# otherwise; allocation_ready asks it whether every machine has them.
profile_flags() {
  local alloc="$1" name="$2" p v
  [ "$alloc" = pipeedge ] || return 0
  for p in $PROFILES; do
    if [ "${p%%=*}" = "$name" ]; then
      v="${p#*=}"
      echo "--profile-block-us ${v%%:*} --profile-head-us ${v#*:}"
      return 0
    fi
  done
  # Otherwise as profile_fleet measured it on this fleet, for this model.
  local f="$OUT/profiles/$MODEL_NAME.txt"
  [ -s "$f" ] || return 0
  v=$(awk -v n="$name" '$1 == n { print $2, $3; exit }' "$f")
  [ -n "$v" ] && echo "--profile-block-us ${v% *} --profile-head-us ${v#* }"
  return 0
}

# profile_fleet times one block and the head of a model on every machine
# (`runner --session --profile`: at the model's shapes, on zeros, fetching
# nothing) and writes what each said to $OUT/profiles/<model>.json, and the
# figures pipeedge plans from to <model>.txt. Collecting the head's cost from
# sessions would take one per candidate head, since a machine pays it only when
# it is the head; this takes seconds a machine, before anything is placed. It
# runs before any session, so no profile shares a GPU with a ring.
profile_fleet() {
  local model="$1" e n out
  local dir="$OUT/profiles" json="$OUT/profiles/$model.json" txt="$OUT/profiles/$model.txt"
  [ -s "$txt" ] && { note "$model: profiles from an earlier start, in $txt"; return 0; }
  mkdir -p "$dir"
  : > "$json.part"
  for e in "${FLEET[@]}"; do
    n=$(field "$e" 1)
    out=$(run_on "$(field "$e" 2)" "cd $(dir_for "$n") || exit 1; env $(env_for "$n") $(bin_for "$n") runner --session --profile --model $model --name $n 2>/dev/null | tail -1" 2>/dev/null)
    if ! printf '%s' "$out" | python3 -c 'import json,sys; d=json.load(sys.stdin); assert d["block_us"] > 0 and d["head_us"] > 0' 2>/dev/null; then
      note "$model: $n gave no profile (${out:-nothing}); pipeedge is skipped for this model"
      rm -f "$json.part"
      return 1
    fi
    printf '%s\n' "$out" >> "$json.part"
  done
  python3 - "$json.part" "$json" "$txt" <<'PY'
import json, sys
part, json_path, txt_path = sys.argv[1:4]
profiles = [json.loads(l) for l in open(part) if l.strip()]
json.dump(profiles, open(json_path, "w"), indent=1)
with open(txt_path, "w") as f:
    for p in profiles:
        f.write(f"{p['name']} {p['block_us']:.1f} {p['head_us']:.1f}\n")
for p in profiles:
    print(f"   {p['name']:<8} {p.get('device', ''):<28} block {p['block_us']:8.0f} us   head {p['head_us']:8.0f} us")
PY
  rm -f "$json.part"
}

# allocation_ready says why an allocation cannot be attempted on this fleet,
# or nothing where it can.
allocation_ready() {
  local alloc="$1" e n
  alloc_flags "$alloc" >/dev/null || { echo "unknown allocation $alloc"; return; }
  case "$alloc" in
    serial|depth[0-9]*|nodraft) [ -n "$DRAFTER" ] || echo "$alloc controls speculation and needs DRAFTER" ;;
    pipeedge)
      for e in "${FLEET[@]}"; do
        n=$(field "$e" 1)
        [ -n "$(profile_flags pipeedge "$n")" ] || { echo "pipeedge needs a profile for $n (PROFILES, or profile_fleet at the start)"; return; }
      done ;;
  esac
}

# cell_id names a cell; a temperature other than 0 is part of the name.
cell_id() {
  local model="$1" k="$2" alloc="$3" temp="$4"
  local id="${model}_k${k}_${alloc}"
  case "$temp" in 0|0.0|"") ;; *) id="${id}_t${temp}" ;; esac
  echo "$id"
}

# Kill by exact process name on every node. Not pkill -f with a pattern that
# appears in this script's own command line, which matches the shell running it
# and has killed these runs twice.
stop_all() {
  for entry in "${FLEET[@]}"; do
    run_on "$(field "$entry" 2)" "pkill -x kafila 2>/dev/null; true" >/dev/null 2>&1 || true
  done
  sleep 2
}
trap 'echo; echo interrupted; stop_all; exit 130' INT TERM

# ask_once runs on the machine hosting the session, not here: the head serves
# on that machine's loopback, and curling 127.0.0.1 from a laptop in another
# country asks the laptop.
#
# Requests go to the ring's head (RSSH, RSERVE, found once the ring forms),
# where the runner is. Any other node answers by proxying to the head through
# the rendezvous, so a request sent to an observing host crossed the world and
# back before the ring saw it: 470ms of a 489ms first token in the smoke test,
# against 19ms at the head. exo is asked at its ring's head too, and the Petals
# client runs beside its first server.
ask_once() {
  local host="$1" url="$2" temp="$3"
  run_on "$host" "RUN_CAP_S=${RUN_CAP_S:-} python3 /tmp/kafila-harness/ask.py '$url' $TOKENS '$(prompt_arg)' $temp $SEED"
}
# prompt_arg is what the clients are given for the current MODEL_NAME: the
# rendered chat prompt's file where there is one, or the prompt itself.
prompt_arg() {
  if [ -s "$OUT/prompts/$MODEL_NAME.txt" ]; then echo "@/tmp/kafila-harness/prompt-$MODEL_NAME.txt"; else echo "$PROMPT"; fi
}

# prefetch warms every node's store for this model before anything is measured.
#
# A node that is still downloading when the ring forms is a node its neighbour
# waits for, and if it waits longer than the link timeout the session fails --
# which is what happened, and which reads as the rendezvous not replying rather
# than as a slow download. Fetching is setup, not measurement, and doing it
# first removes it from the loop entirely.
#
# It works by running one short session per allocation and stopping as soon as
# every node reports its shard loaded: each allocation asks for different block
# ranges, and the store keeps what it fetched, so the timed run that follows
# finds everything already there.
prefetch() {
  local model="$1"
  MODEL_NAME="$model"
  say "prefetch $model"
  for alloc in $ALLOCS; do
    # Nothing to warm for a cell that is already recorded. Prefetch forms a
    # real session per allocation, so without this a rerun aimed at one missing
    # cell pays for every other allocation's session first -- including the
    # ones already known to be unservable, which fail again, slowly, to tell us
    # what is already written down.
    local pending="" t
    for t in $TEMPERATURES; do
      [ -s "$OUT/$(cell_id "$model" "${#FLEET[@]}" "$alloc" "$t").json" ] || pending=1
    done
    if [ -z "$pending" ]; then
      note "prefetch $alloc: skipped, its cells are recorded"
      continue
    fi
    # Nor for one whose shards an earlier start already put in place: a run in
    # rounds (rounds.sh) starts the sweep once a round, and each start used to
    # form a prefetch session for every allocation again, about an hour of a
    # fleet per model over five rounds, to load what was already on disk. A
    # prefetch that finished leaves a mark; so does any session with a result.
    local mark="$OUT/prefetched/$model-$alloc"
    if [ -e "$mark" ] || compgen -G "$OUT/$(cell_id "$model" "${#FLEET[@]}" "$alloc" 0)_s*.json" >/dev/null; then
      note "prefetch $alloc: skipped, its shards were placed by an earlier start"
      continue
    fi
    local unready
    unready=$(allocation_ready "$alloc")
    if [ -n "$unready" ]; then
      note "prefetch $alloc: skipped, $unready"
      continue
    fi
    check_stop
    local flags
    flags=$(alloc_flags "$alloc")
    stop_all
    local he="${FLEET[0]}" hn hs hst
    hn=$(field "$he" 1); hs=$(field "$he" 2); hst=$(field "$he" 5)
    run_on "$hs" "mkdir -p $hst/log; cd $(dir_for "$hn") || exit 1; $(detach "$hs") env $(env_for "$hn") OLLAMA_MODELS=$hst KAFILA_FETCH_WORKERS=32 \
      $(bin_for "$hn") runner --session --host --model $model --members ${#FLEET[@]} \
      --rendezvous $RV --serve $(field "$he" 3) --port $(field "$he" 4) --name $hn $flags $(member_flags "$alloc" "$hn") \
      --concurrency $CONCURRENCY ${CONTEXT:+--context $CONTEXT} --record off > $hst/log/prefetch-$alloc-$hn.log 2>&1 < /dev/null &" >/dev/null 2>&1
    local code=""
    for _ in $(seq 1 40); do
      code=$(run_on "$hs" "grep -a 'session code' $hst/log/prefetch-$alloc-$hn.log 2>/dev/null | awk '{print \$3}' | head -1")
      [ -n "$code" ] && break
      sleep 3
    done
    [ -n "$code" ] || { note "prefetch $alloc: host did not open"; continue; }
    for ((i = 1; i < ${#FLEET[@]}; i++)); do
      local e="${FLEET[$i]}" n ss st
      n=$(field "$e" 1); ss=$(field "$e" 2); st=$(field "$e" 5)
      run_on "$ss" "mkdir -p $st/log; cd $(dir_for "$n") || exit 1; $(detach "$ss") env $(env_for "$n") OLLAMA_MODELS=$st KAFILA_FETCH_WORKERS=32 \
        $(bin_for "$n") runner --session --rendezvous $RV --code $code \
        --serve $(field "$e" 3) --port $(field "$e" 4) --name $n $(member_flags "$alloc" "$n") --record off > $st/log/prefetch-$alloc-$n.log 2>&1 < /dev/null &" >/dev/null 2>&1
    done
    # Wait for every node to report its shard loaded. That is the point at
    # which nothing is left to download, whether or not the ring then closes.
    #
    # A plan that cannot be served is a legitimate outcome and has to be one of
    # the ways out of this loop. An even division gives every machine the same
    # share, which the smallest machine may not be able to hold: qwen3-32b split
    # five ways is 13 blocks of about a gigabyte each against a 10 GB card, and
    # no context setting rescues that. The host says so and exits --
    #
    #   session: rtx3080 was given 8 blocks and can hold 7 at this context
    #
    # -- and this loop went on reporting "0/5 ready" at a fleet where nothing was
    # running, for as long as it was allowed to, because it only ever asked
    # whether the shards had loaded and never whether anyone was still there.
    local loaded=0 tick=0 gone=""
    for _ in $(seq 1 360); do
      loaded=0
      local sizes=""
      for ((i = 0; i < ${#FLEET[@]}; i++)); do
        local e="${FLEET[$i]}" en es est
        en=$(field "$e" 1); es=$(field "$e" 2); est=$(field "$e" 5)
        # A machine the planner left out of the ring holds no shard and
        # observes; it has nothing to fetch, so it is as ready as it will be.
        if run_on "$es" "grep -qaE 'shard loaded|msg=observing' $est/log/prefetch-$alloc-$en.log 2>/dev/null"; then
          loaded=$((loaded + 1)); sizes="$sizes $en:ready"
        else
          sizes="$sizes $en:$(run_on "$es" "du -sh $est 2>/dev/null | cut -f1" 2>/dev/null)"
        fi
      done
      [ "$loaded" -eq "${#FLEET[@]}" ] && break

      # Has the host given up? Its own error is the useful thing to report, so
      # it is read out rather than summarised.
      # An exit status cannot answer this. pgrep returns 1 for "no such process"
      # and ssh returns 255 when the connection itself failed, and this fleet
      # drops connections often enough that ControlMaster was added for it.
      # Reading either as a death killed a live allocation mid-fetch and then
      # reported it as one that had exited without saying why, which is exactly
      # what it looked like: a log that stops in the middle of a download with no
      # error in it. So the answer is carried in the output instead, where a
      # failed connection leaves nothing at all and is treated as not knowing
      # rather than as bad news.
      local alive
      # The host's own process, by its flags, not any kafila on the machine: a
      # test that runs every member on one machine kept a dead host "alive"
      # through a member's process, and waited an hour on it.
      #
      # The bracket keeps the pattern from matching itself. pgrep -f reads every
      # command line, and the shell ssh starts to run this one has the pattern
      # in its own, so a plain pattern always found a process: once a host
      # that had refused an even split and exited was reported alive, and the
      # sweep waited on it instead of recording the refusal.
      alive=$(run_on "$hs" "pgrep -f -- '[r]unner --session --host .*--name $hn ' >/dev/null 2>&1 && echo alive || echo dead" 2>/dev/null)
      if [ "$alive" = "dead" ]; then
        gone=$(run_on "$hs" "grep -a '^Error:' $hst/log/prefetch-$alloc-$hn.log 2>/dev/null | tail -1")
        [ -n "$gone" ] || gone="the host exited without saying why"
        break
      fi

      tick=$((tick + 1))
      if [ $((tick % 3)) -eq 0 ]; then
        printf '   %s  %d/%d ready %s\n' "$alloc" "$loaded" "${#FLEET[@]}" "$sizes"
      fi
      sleep 10
    done

    if [ -n "$gone" ]; then
      # Two very different things end a session early and only one is a result.
      #
      # "Error: session: ..." is the planner refusing a plan it cannot serve --
      # the smallest machine handed a share it cannot hold. That is a fact about
      # this fleet and this allocation and belongs in the table.
      #
      # Anything else is an accident of the attempt: an alignment that timed out
      # while a node was still fetching, a link that never dialled. Those say
      # nothing about whether the allocation is servable, and recording one as
      # though they did put "cannot be served on this fleet" against qwen3-32b
      # under the memory baseline when the real problem was a slow download.
      # Retried with the shards already on disk, that same cell formed in 70
      # seconds.
      local verdict=failed
      case "$gone" in
        *"Error: session:"*) verdict=unservable ;;
      esac
      if [ "$verdict" = unservable ]; then
        note "$alloc: cannot be served on this fleet — $gone"
      else
        note "$alloc: attempt failed, which is not a verdict on the allocation — $gone"
      fi
      # Recorded as a cell, because it is one. An allocation that will not form
      # is a result about that allocation, and leaving a gap in the table would
      # read as an experiment nobody got round to running.
      # A verdict is recorded as a cell. A failed attempt is not: leaving no
      # file behind means the next run tries it again, which is what should
      # happen to something that might simply work next time.
      if [ "$verdict" = unservable ]; then
        for t in $TEMPERATURES; do
        python3 -c '
import json, sys
model, k, alloc, why, dest = sys.argv[1:6]
json.dump({"cell": f"{model}_k{k}_{alloc}", "model": model, "k": int(k),
           "allocation": alloc, "formed": False, "unservable": True, "why": why},
          open(dest, "w"), indent=1)' \
          "$model" "${#FLEET[@]}" "$alloc" "$gone" \
          "$OUT/$(cell_id "$model" "${#FLEET[@]}" "$alloc" "$t").json"
        done
      fi
      stop_all
      continue
    fi
    note "$alloc: $loaded/${#FLEET[@]} nodes hold their shards"
    if [ "$loaded" -eq "${#FLEET[@]}" ]; then
      mkdir -p "$OUT/prefetched" && date -u +%FT%TZ > "$OUT/prefetched/$model-$alloc"
    fi
  done
  stop_all
}

# One session of one cell.
#
# The session index is part of the cell id, so each session writes its own
# result, its own trace and its own per-node logs. That matters for more than
# tidiness: the head is found by grepping the node logs for "ring head ready",
# and a log left over from an earlier session of the same cell would answer for
# a ring that is no longer running.
# keep_logs copies every node's log for a session into the results, whatever
# became of it: a session that failed is diagnosed from them, and one that
# succeeded is checked against them.
keep_logs() {
  local cell="$1" k="$2" entry n ss st
  mkdir -p "$OUT/logs/$cell"
  for entry in "${FLEET[@]:0:$k}"; do
    n=$(field "$entry" 1); ss=$(field "$entry" 2); st=$(field "$entry" 5)
    run_on "$ss" "cat $st/log/$cell-$n.log 2>/dev/null" > "$OUT/logs/$cell/$n.log" 2>/dev/null
  done
}

# keep_records copies every node's records for a session into the results.
# Each node writes its own (run manifest, plan, links) where it ran; left
# there, they were lost with the rented box.
keep_records() {
  local cell="$1" k="$2" entry n ss st
  for entry in "${FLEET[@]:0:$k}"; do
    n=$(field "$entry" 1); ss=$(field "$entry" 2); st=$(field "$entry" 5)
    mkdir -p "$OUT/records/$cell/$n"
    run_on "$ss" "cd $st/records/$cell 2>/dev/null && tar -cf - ." 2>/dev/null \
      | tar -xf - -C "$OUT/records/$cell/$n" 2>/dev/null
    [ -n "$(ls -A "$OUT/records/$cell/$n" 2>/dev/null)" ] || note "$n: no records came back"
  done
}

run_session() {
  local model="$1" k="$2" alloc="$3" temp="$4" idx="$5"
  MODEL_NAME="$model"
  local cell
  cell="$(cell_id "$model" "$k" "$alloc" "$temp")_s${idx}"
  local dest="$OUT/$cell.json"

  if [ -s "$dest" ]; then note "skip $cell (recorded)"; return 0; fi
  check_stop

  local flags
  flags=$(alloc_flags "$alloc") || { note "unknown allocation $alloc"; return 1; }

  say "$cell"
  stop_all

  local host_entry="${FLEET[0]}"
  local hname hssh hserve hring hstore
  hname=$(field "$host_entry" 1); hssh=$(field "$host_entry" 2)
  hserve=$(field "$host_entry" 3); hring=$(field "$host_entry" 4); hstore=$(field "$host_entry" 5)

  # Remove the trace before the cell rather than trusting the cell to overwrite
  # it. The runner truncates on open, so this only matters when a cell dies
  # before opening one -- and that is exactly when a stale file would be
  # collected below and summarised as though it belonged to this cell. A
  # cancelled run's trace was read as the next run's once already; the cost of
  # not repeating it is one rm.
  run_on "$hssh" "rm -f $hstore/trace-$cell.ndjson" >/dev/null 2>&1

  run_on "$hssh" "mkdir -p $hstore/log; cd $(dir_for "$hname") || exit 1; $(detach "$hssh") env $(env_for "$hname") OLLAMA_MODELS=$hstore KAFILA_FETCH_WORKERS=32 \
    $(bin_for "$hname") runner --session --host --model $model --members $k \
    --rendezvous $RV --serve $hserve --port $hring --name $hname $flags $(member_flags "$alloc" "$hname") \
    --concurrency $CONCURRENCY ${CONTEXT:+--context $CONTEXT} --trace $hstore/trace-$cell.ndjson --record $hstore/records/$cell > $hstore/log/$cell-$hname.log 2>&1 < /dev/null &" >/dev/null 2>&1

  local code=""
  for _ in $(seq 1 40); do
    code=$(run_on "$hssh" "grep -a 'session code' $hstore/log/$cell-$hname.log 2>/dev/null | awk '{print \$3}' | head -1")
    [ -n "$code" ] && break
    sleep 3
  done
  # Not a verdict on the allocation: nothing is recorded, so the session is
  # tried again (run_cell) or by the next run.
  if [ -z "$code" ]; then
    note "host never opened a session; not recorded, so it is tried again"
    run_on "$hssh" "tail -4 $hstore/log/$cell-$hname.log"
    keep_logs "$cell" "$k"
    return 1
  fi
  note "session $code"

  local i   # its own, not a caller's: a caller looping over sessions with i lost its place
  for ((i = 1; i < k; i++)); do
    local e="${FLEET[$i]}" n ss sv rg st
    n=$(field "$e" 1); ss=$(field "$e" 2); sv=$(field "$e" 3); rg=$(field "$e" 4); st=$(field "$e" 5)
    run_on "$ss" "mkdir -p $st/log; cd $(dir_for "$n") || exit 1; $(detach "$ss") env $(env_for "$n") OLLAMA_MODELS=$st KAFILA_FETCH_WORKERS=32 \
      $(bin_for "$n") runner --session --rendezvous $RV --code $code \
      --serve $sv --port $rg --name $n $(member_flags "$alloc" "$n") --trace $st/trace-$cell.ndjson --record $st/records/$cell > $st/log/$cell-$n.log 2>&1 < /dev/null &" >/dev/null 2>&1
  done

  # Forming includes fetching, which for a model this fleet has not seen is the
  # long pole and has nothing to do with the planner. Timed apart from it.
  local t0 formed=0
  t0=$(date +%s)
  for _ in $(seq 1 240); do
    # The head is wherever the planner put it, which need not be the host: on a
    # fleet whose fastest machine is not the one that opened the session, the
    # host logs "ring node ready" and the head logs "ring head ready" somewhere
    # else entirely. Looking only at the host's log reported a ring that had
    # been serving for twenty minutes as never formed.
    for _e in "${FLEET[@]}"; do
      if run_on "$(field "$_e" 2)" "grep -qa 'ring head ready' $(field "$_e" 5)/log/$cell-$(field "$_e" 1).log 2>/dev/null"; then formed=1; break 2; fi
    done
    if run_on "$hssh" "grep -qa '^Error' $hstore/log/$cell-$hname.log 2>/dev/null"; then break; fi
    sleep 5
  done
  local ready=$(( $(date +%s) - t0 ))

  if [ "$formed" -ne 1 ]; then
    note "the ring never formed (${ready}s)"
    for entry in "${FLEET[@]:0:$k}"; do
      local fn fs fst
      fn=$(field "$entry" 1); fs=$(field "$entry" 2); fst=$(field "$entry" 5)
      printf '     %-7s %s\n' "$fn" "$(run_on "$fs" "grep -a '^Error' $fst/log/$cell-$fn.log 2>/dev/null | tail -1 | cut -c1-110")"
    done
    keep_logs "$cell" "$k"
    local why
    why=$(run_on "$hssh" "grep -a '^Error' $hstore/log/$cell-$hname.log 2>/dev/null | tail -1")
    # Only the planner refusing a plan it cannot serve ("Error: session: ...")
    # is a result about the allocation. Anything else, a ring that timed out
    # while a node was still fetching or a link that never dialled, is an
    # accident of this attempt and is not recorded, so it is tried again.
    case "$why" in
      *"Error: session:"*) ;;
      *)
        note "not a verdict on the allocation (${why:-nothing said why}); not recorded, so it is tried again"
        return 1 ;;
    esac
    python3 -c '
import json, sys
cell, model, k, alloc, ready, why = sys.argv[1:7]
json.dump({"cell": cell, "model": model, "k": int(k), "allocation": alloc,
           "formed": False, "unservable": True, "ready_s": int(ready), "why": why},
          open(sys.argv[7], "w"), indent=1)' \
      "$cell" "$model" "$k" "$alloc" "$ready" "$why" "$dest"
    return 1
  fi
  note "formed in ${ready}s"

  sleep 5
  # The head: where the runner is, and where requests go (see ask_once).
  local RSSH="$hssh" RSERVE="$hserve"
  for _e in "${FLEET[@]}"; do
    if run_on "$(field "$_e" 2)" "grep -qa 'ring head ready' $(field "$_e" 5)/log/$cell-$(field "$_e" 1).log 2>/dev/null"; then
      RSSH=$(field "$_e" 2)
      RSERVE=$(run_on "$RSSH" "grep -a 'ring head ready' $(field "$_e" 5)/log/$cell-$(field "$_e" 1).log | grep -o 'serve=[^ ]*' | head -1 | sed 's/.*://'")
      [ -n "$RSERVE" ] || RSERVE=$(field "$_e" 3)
      note "requests go to $(field "$_e" 1), the ring's head, on port $RSERVE"
      break
    fi
  done
  # A warm-up first, apart from the runs, as the baselines have: the first
  # request of a session pays for compiling and caches the rest find ready.
  local warm
  warm=$(ask_once "$RSSH" "http://127.0.0.1:$RSERVE" "$temp" 2>/dev/null)
  [ -z "$warm" ] && warm='{"tokens":0,"seconds":0,"tok_s":0,"text":""}'
  printf '     warm: %s\n' "$(echo "$warm" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("%d tokens, %.1f tok/s" % (d["tokens"], d["tok_s"]))')"
  local runs="[]"
  for ((r = 0; r < REPEATS; r++)); do
    local one
    one=$(ask_once "$RSSH" "http://127.0.0.1:$RSERVE" "$temp" 2>/dev/null)
    [ -z "$one" ] && one='{"tokens":0,"seconds":0,"tok_s":0,"text":""}'
    runs=$(python3 -c "
import json,sys
a=json.loads(sys.argv[1]); a.append(json.loads(sys.argv[2])); print(json.dumps(a))" "$runs" "$one")
    printf '     run %d: %s\n' "$((r + 1))" "$(echo "$one" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("%.1f tok/s" % d["tok_s"])')"
  done

  # P7: the same session asked by several clients at once, on every allocation.
  #
  # This ran on planner cells alone, on the reasoning that the question was
  # whether splitting hides the network wait rather than whether a naive
  # division also does. That was the wrong question, and the qwen3-8b cells
  # showed it: at one request the five allocations are within 8 per cent of each
  # other, because 85-92 per cent of a circuit is network and no allocation can
  # move that. What the planner does move is the slowest stage -- 27.5ms down to
  # 6.5 -- and the slowest stage is not the per-user rate, it is the ceiling on
  # the aggregate. Predicted 36 tok/s against 154, a factor of 4.2, and none of
  # it observable without asking the baselines the same question.
  #
  # So the comparison the paper needs is every allocation under load, and
  # measuring it only where it was expected to look good would have been the
  # wrong experiment as well as a weaker one.
  local loads="[]"
  for c in $LOADS; do
    local agg
    agg=$(run_on "$RSSH" "RUN_CAP_S=${RUN_CAP_S:-} python3 /tmp/kafila-harness/ask_many.py 'http://127.0.0.1:$RSERVE' $TOKENS $c '$(prompt_arg)' $temp $SEED" 2>/dev/null)
    # A load that produced nothing is said so rather than skipped in silence.
    # The client raised NameError on every call for the whole life of this
    # sweep -- pool.map re-raised it, nothing reached stdout, and each cell
    # recorded an empty list that read exactly like a load that had not been
    # asked for. P7 was never measured and nothing said so.
    if [ -z "$agg" ]; then
      printf '     load %-2s: no result — the client produced nothing\n' "$c"
      continue
    fi
    loads=$(python3 -c "
import json,sys
a=json.loads(sys.argv[1]); a.append(json.loads(sys.argv[2])); print(json.dumps(a))" "$loads" "$agg")
    printf '     load %-2s: %s\n' "$c" "$(echo "$agg" | python3 "$HERE/load_line.py")"
  done

  # The trace is where the internals are: what each stage actually computed
  # for, which one was the bottleneck -- that is what the planner lowers -- and
  # how much of the round trip was not computing at all, which is the network.
  # End-to-end tokens a second says what happened; this says why.
  #
  # The trace has to come from the head. Only the head records whole circuits;
  # every other member sees its own stage and nothing else, so a trace taken
  # from a middle node summarises to an empty circuit and the cell loses its
  # bottleneck, its stages and its network share. The head is wherever the
  # planner put it, so it is found rather than assumed.
  local circuit="{}" headssh="" headstore=""
  for _e in "${FLEET[@]}"; do
    local _n _s _t
    _n=$(field "$_e" 1); _s=$(field "$_e" 2); _t=$(field "$_e" 5)
    if run_on "$_s" "grep -qa 'ring head ready' $_t/log/$cell-$_n.log 2>/dev/null"; then
      headssh="$_s"; headstore="$_t"; note "head was $_n"; break
    fi
  done
  if [ -n "$headssh" ] && run_on "$headssh" "test -s $headstore/trace-$cell.ndjson"; then
    run_on "$headssh" "cat $headstore/trace-$cell.ndjson" > "$OUT/$cell.trace.ndjson" 2>/dev/null
    circuit=$("$CIRCUIT" < "$OUT/$cell.trace.ndjson" 2>/dev/null || echo "{}")
  fi

  local plan order edges
  plan=$(run_on "$hssh" "grep -ha 'planned stage' $hstore/log/$cell-$hname.log | sed 's/.*msg=//'" | python3 "$HERE/parse_kv.py")
  order=$(run_on "$hssh" "grep -ha 'ring ordered' $hstore/log/$cell-$hname.log | sed 's/.*msg=//'" | python3 "$HERE/parse_kv.py")
  # Every member's edges, not only the head's. The head sees its own two, which
  # is at most 2 of the m edges in a ring, and the direct rate needs all of
  # them.
  local edgelines=""
  for entry in "${FLEET[@]}"; do
    local en es est
    en=$(field "$entry" 1); es=$(field "$entry" 2); est=$(field "$entry" 5)
    edgelines+=$(run_on "$es" "grep -ha 'edge went direct\|edge stays relayed' $est/log/$cell-$en.log 2>/dev/null | sed 's/.*msg=//' | sed 's/^/observer=$en /'" 2>/dev/null)
    edgelines+=$'\n'
  done
  edges=$(printf '%s' "$edgelines" | python3 "$HERE/parse_kv.py")

  keep_logs "$cell" "$k"
  keep_records "$cell" "$k"

  python3 - "$dest" "$cell" "$model" "$k" "$alloc" "$ready" "$runs" "$plan" "$order" "$edges" "$loads" "$circuit" "${CONTEXT:-}" "$CONCURRENCY" "$temp" "$flags $(member_flags "$alloc" "$hname")" "$OUT/records/$cell" "$warm" <<'PY' || { note "not recorded, so it is tried again"; return 1; }
import glob, json, sys
dest, cell, model, k, alloc, ready, runs, plan, order, edges, loads, circuit, context, concurrency, temp, flags, records, warmup = sys.argv[1:19]
runs = json.loads(runs)
warmup = json.loads(warmup) if warmup.strip() else {}
warm = [r for r in runs if r.get("tokens")]      # the warm-up was apart

# A session whose warm runs produced no tokens measured nothing. Written as a
# cell, it read as a formed ring with no throughput, which the merge then
# carried as a session that had happened. Left unwritten, it is tried again.
if not warm:
    print(f"   {cell}: the ring formed but no warm run produced a token")
    raise SystemExit(3)

rates = sorted(r["tok_s"] for r in warm)
texts = {r["text"] for r in runs if r.get("tokens")}

# The division, from the host's "planned stage" lines, or where the host
# observed and printed none (the planner left it out of the ring), from the
# plan in the records every node wrote.
stages = json.loads(plan) if plan.strip() else []
if not stages:
    for f in sorted(glob.glob(f"{records}/*/*.json")):
        try:
            p = json.load(open(f)).get("plan") or {}
        except (OSError, ValueError):
            continue
        members = {m.get("id"): m for m in p.get("members") or []}
        for a in p.get("assignments") or []:
            m = members.get(a.get("member_id")) or {}
            b = a.get("blocks") or {}
            stages.append({"name": (m.get("capability") or {}).get("name"),
                           "blocks": f"[{b.get('Start')},{b.get('End')})", "head": bool(a.get("head"))})
        if stages:
            break

json.dump({
    "cell": cell, "model": model, "k": int(k), "allocation": alloc,
    "formed": True, "ready_s": int(ready),
    "context": int(context) if context else None,
    "concurrency": int(concurrency),
    "temperature": float(temp),
    "host_flags": flags.split(),
    "warm": warmup,
    "runs": runs,
    "tok_s_median": rates[len(rates) // 2] if rates else None,
    # Only meaningful greedy: at any other temperature runs differ by design.
    "deterministic": len(texts) <= 1 if float(temp) == 0 else None,
    "text": next(iter(texts), ""),
    "loads": json.loads(loads) if loads.strip() else [],
    "circuit": json.loads(circuit) if circuit.strip() else {},
    "stages": stages,
    "ordering": (json.loads(order) or [{}])[-1] if order.strip() else {},
    "edges": json.loads(edges) if edges.strip() else [],
}, open(dest, "w"), indent=1)

c = json.loads(circuit) if circuit.strip() else {}

# Say when the trace could not be reduced to per-request waits, rather than
# leaving a zero in the file to be read later as a fast first token. A cell that
# cannot report this has a trace holding more than one session or more than one
# request, and every stage figure beside it is an average across them.
if c.get("ttft_unsound"):
    print(f"   WARNING: {c['ttft_unsound']} request group(s) could not be segmented;"
          " the trace holds more than one session — TTFT withheld")
elif c.get("ttft_requests"):
    print(f"   ttft {c['ttft_ms']:.0f}ms median of {c['ttft_requests']}"
          f" ({c['ttft_min_ms']:.0f}-{c['ttft_max_ms']:.0f}ms),"
          f" {c.get('prefill_chunks', 0)} prefill chunk(s)")

print("   wrote", dest)
PY
}

# One cell: SESSIONS independent sessions, merged into a median and a spread.
#
# Each session forms its own ring and punches its own edges, so the variation
# between them is the variation the single-session design was blind to. The
# merged file keeps the single-session field names at the top level, so the
# table and figure generators read it unchanged.
run_cell() {
  local model="$1" k="$2" alloc="$3" temp="$4"
  MODEL_NAME="$model"
  local cell
  cell=$(cell_id "$model" "$k" "$alloc" "$temp")
  local dest="$OUT/$cell.json"

  if [ -s "$dest" ]; then note "skip $cell (recorded)"; return 0; fi
  local unready
  unready=$(allocation_ready "$alloc")
  if [ -n "$unready" ]; then note "skip $cell: $unready"; return 0; fi

  # Every session, and each that failed for a reason that may not recur tried
  # again up to SESSION_RETRIES times. A transient failure used to be written as
  # a cell and never tried again.
  local i try missing
  for try in $(seq 0 "$SESSION_RETRIES"); do
    missing=0
    for i in $(seq 1 "$SESSIONS"); do
      [ -n "$ONLY_SESSION" ] && [ "$i" != "$ONLY_SESSION" ] && continue
      [ -s "$OUT/${cell}_s$i.json" ] && continue
      [ "$try" -gt 0 ] && note "trying ${cell}_s$i again ($try of $SESSION_RETRIES)"
      run_session "$model" "$k" "$alloc" "$temp" "$i" || missing=$((missing + 1))
    done
    [ "$missing" -eq 0 ] && break
  done

  finish_cell "$model" "$k" "$alloc" "$temp"
}

# finish_cell merges a cell's sessions into the cell, once every one has a
# result. One left short is left unmerged, so the next run fills in what is
# missing rather than taking four sessions as the cell.
finish_cell() {
  local model="$1" k="$2" alloc="$3" temp="$4"
  MODEL_NAME="$model"
  local cell dest i missing=0
  cell=$(cell_id "$model" "$k" "$alloc" "$temp")
  dest="$OUT/$cell.json"
  [ -s "$dest" ] && return 0
  [ -n "$(allocation_ready "$alloc")" ] && return 0
  for i in $(seq 1 "$SESSIONS"); do
    [ -s "$OUT/${cell}_s$i.json" ] || missing=$((missing + 1))
  done
  if [ "$missing" -gt 0 ]; then
    note "$cell: $missing of $SESSIONS sessions have no result; left unmerged for the next run"
    return 1
  fi

  if python3 "$HERE/merge_sessions.py" "$dest" "$OUT" "$cell" "$SESSIONS"; then
    note "$(python3 - "$dest" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if not d.get("formed"):
    print(f"{d['cell']}: no session formed"); raise SystemExit
sp = (d.get("spread") or {}).get("tok_s_median") or {}
n, tot = d.get("sessions_formed"), d.get("sessions_attempted")
line = f"{d['cell']}: {n}/{tot} sessions, {d['tok_s_median']:.2f} tok/s"
if sp.get("n", 0) > 1:
    line += f" (range {sp['min']:.2f}-{sp['max']:.2f}, {sp['rel_range']*100:.0f}% of median)"
if not (d.get("stable_across_sessions") or {}).get("division", True):
    line += "  [division differed between sessions]"
print(line)
PY
)"
  fi
}

# The asker has to be where the session is, with the stream reader it shares.
for entry in "${FLEET[@]}"; do
  h=$(field "$entry" 2)
  if [ "$h" = "LOCAL" ]; then
    mkdir -p /tmp/kafila-harness && cp "$HERE/ask.py" "$HERE/ask_many.py" "$HERE/stream.py" /tmp/kafila-harness/
  else
    run_on "$h" "mkdir -p /tmp/kafila-harness" && \
      scp -q "${SSH_OPTS[@]}" "$HERE/ask.py" "$HERE/ask_many.py" "$HERE/stream.py" "$h:/tmp/kafila-harness/" || \
      { echo "cannot copy the client to $h" >&2; exit 1; }
  fi
done

# Build the summariser from this tree rather than running whatever binary is
# lying beside it. The path used to reach outside the repository entirely, and
# a rebuilt copy inside it was ignored in favour of a stale one three
# directories up -- so a cell was summarised by code that predated the fix it
# was meant to verify, and the fields that would have said so were simply
# absent.
CIRCUIT="$HERE/.circuit-bin"
if ! (cd "$HERE" && go build -o "$CIRCUIT" ./circuit); then
  echo "cannot build the trace summariser; stopping rather than recording cells without one" >&2
  exit 1
fi

say "fleet"
for entry in "${FLEET[@]}"; do
  n=$(field "$entry" 1); ss=$(field "$entry" 2); st=$(field "$entry" 5)
  # Free disk where the store is: each machine holds its share of every model
  # in the sweep, and on a fleet that also runs the baselines, their copies too.
  free=$(run_on "$ss" "mkdir -p $st && df -Pk $st | awk 'NR==2 {print int(\$4 / 1048576)}'" 2>/dev/null)
  printf '   %-7s %-24s %s GB free\n' "$n" "$(run_on "$ss" "hostname" 2>/dev/null || echo unreachable)" "${free:-?}"
  if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_GB" ]; then
    note "WARNING: $n has ${free} GB free at $st, under MIN_FREE_GB=$MIN_FREE_GB"
  fi
done
note "models:      $MODELS"
note "members:     ${#FLEET[@]} (the whole testbed)"
note "allocations: $ALLOCS"
note "sessions:    $SESSIONS per cell, $REPEATS prompts each"
note "temperature: $TEMPERATURES"
[ -n "$DRAFTER" ] && note "drafter:     $DRAFTER"
note_round || write_provenance

# Each model's prompt, rendered through its chat template where TEMPLATE_REPOS
# names a repository, written beside the results and copied to every machine.
mkdir -p "$OUT/prompts"
for m in $MODELS; do
  repo=""
  for t in $TEMPLATE_REPOS; do [ "${t%%=*}" = "$m" ] && repo="${t#*=}"; done
  if [ -n "$repo" ]; then
    "$TEMPLATE_PYTHON" -I "$HERE/chat_prompt.py" "$repo" "$PROMPT" > "$OUT/prompts/$m.txt" 2>/dev/null && [ -s "$OUT/prompts/$m.txt" ] \
      || { echo "could not render $m's chat prompt from $repo with $TEMPLATE_PYTHON" >&2; exit 1; }
    note "$m: the prompt through $repo's chat template"
  else
    rm -f "$OUT/prompts/$m.txt"
    note "$m: no chat template named, so the prompt is sent as it is"
  fi
  for entry in "${FLEET[@]}"; do
    h=$(field "$entry" 2)
    [ -s "$OUT/prompts/$m.txt" ] || continue
    if [ "$h" = LOCAL ]; then cp "$OUT/prompts/$m.txt" "/tmp/kafila-harness/prompt-$m.txt"
    else run_on "$h" "cat > /tmp/kafila-harness/prompt-$m.txt" < "$OUT/prompts/$m.txt" || { echo "cannot copy the prompt to $h" >&2; exit 1; }; fi
  done
done
python3 - "$OUT/provenance.json" "$OUT/prompts" "$TEMPLATE_REPOS" <<'PY'
import json, os, sys
path, prompts, repos = sys.argv[1:4]
p = json.load(open(path))
p["chat_template"] = dict(t.split("=", 1) for t in repos.split())
p["prompt_sent"] = {f[:-4]: open(os.path.join(prompts, f)).read() for f in sorted(os.listdir(prompts)) if f.endswith(".txt")}
json.dump(p, open(path, "w"), indent=1)
PY

K=${#FLEET[@]}

# PipeEdge's profiles, one per machine per model, before any session runs.
if [ -z "$PROFILES" ] && [[ " $ALLOCS " == *" pipeedge "* ]]; then
  for m in $MODELS; do
    say "profile $m"
    profile_fleet "$m" || true
  done
fi

# run_interleaved runs every allocation's sessions in turn, the first session
# of each allocation, then the second of each, rather than all five of one
# allocation before the next. A wide-area network drifts over an afternoon, and
# five sessions of one allocation run back to back sample one stretch of it:
# the allocation that ran first would be compared on a different network from
# the one that ran last. Interleaved, every allocation samples the same
# stretches. Retries come after a whole round, in the same order.
run_interleaved() {
  local model="$1" temp="$2" try sess alloc cell missing why
  # sess, not i: run_session loops over members with an i of its own, and
  # bash scopes names dynamically, so an i here was overwritten mid-round.
  MODEL_NAME="$model"
  for alloc in $ALLOCS; do
    cell=$(cell_id "$model" "$K" "$alloc" "$temp")
    [ -s "$OUT/$cell.json" ] && { note "skip $cell (recorded)"; continue; }
    why=$(allocation_ready "$alloc")
    [ -n "$why" ] && note "skip $cell: $why"
  done
  for try in $(seq 0 "$SESSION_RETRIES"); do
    missing=0
    for sess in $(seq 1 "$SESSIONS"); do
      [ -n "$ONLY_SESSION" ] && [ "$sess" != "$ONLY_SESSION" ] && continue
      for alloc in $ALLOCS; do
        check_stop
        cell=$(cell_id "$model" "$K" "$alloc" "$temp")
        [ -s "$OUT/$cell.json" ] && continue
        [ -n "$(allocation_ready "$alloc")" ] && continue
        [ -s "$OUT/${cell}_s$sess.json" ] && continue
        [ "$try" -gt 0 ] && note "trying ${cell}_s$sess again ($try of $SESSION_RETRIES)"
        MODEL_NAME="$model"
        run_session "$model" "$K" "$alloc" "$temp" "$sess" || missing=$((missing + 1))
      done
    done
    [ "$missing" -eq 0 ] && break
  done
  for alloc in $ALLOCS; do
    finish_cell "$model" "$K" "$alloc" "$temp" || true
  done
}

for model in $MODELS; do
  check_stop
  prefetch "$model"
  for temp in $TEMPERATURES; do
    if [ "$INTERLEAVE" = 1 ]; then
      run_interleaved "$model" "$temp"
    else
      for alloc in $ALLOCS; do
        run_cell "$model" "$K" "$alloc" "$temp"
      done
    fi
  done
done

stop_all
say "done"
note "$(ls "$OUT" | wc -l | tr -d ' ') cells in $OUT"
