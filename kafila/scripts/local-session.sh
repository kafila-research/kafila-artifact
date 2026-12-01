#!/usr/bin/env bash
# local-session.sh: run a fleet as a session of processes on this machine.
#
#   scripts/local-session.sh -f fleet.json [-s sites.json] -m model [options]
#
# Starts a rendezvous on loopback and one process per machine in the fleet
# file (session.Fleet), each declaring that machine's memory, bandwidth,
# overhead and site, so the planner divides for the fleet and the ring pays
# the delays between sites. The first machine hosts. Once the session serves
# it sends one prompt, prints the answer, and leaves every node's log and
# record in the output directory.
#
# A fleet file, and a table of one-way delays between its sites:
#
#   {"machines": [
#     {"name": "eu-a", "memory_gb": 6, "bandwidth_gbps": 900, "dispatch_us": 30, "site": "eu"},
#     {"name": "au-c", "memory_gb": 6, "bandwidth_gbps": 140, "dispatch_us": 60, "site": "au"}]}
#   {"eu": {"au": 140}}
#
# The same fleet file plans offline: go run ./x/cluster/session/cmd/plan.
#
# Every process shares this machine's real memory and device, so a fleet whose
# declared memory is larger than this machine's cannot load a large model:
# emulate with small ones (qwen3-0.6b, ministral-3-3b-8bit). Uses nohup and
# plain ports, so it runs on macOS and Linux alike, and needs python3 to read
# the fleet file.
#
# Options:
#   -b binary        the kafila binary (default ./kafila)
#   -o dir           output directory (default ./local-session-out)
#   -c n             concurrency to reserve for (default 2)
#   -x n             context to reserve for (default 2048)
#   -p prompt        the prompt to send
#   -e "flags"       extra flags for the host, such as "--membership all"
#   -k               keep the session running after the prompt (Ctrl-C ends it)
set -u

bin=./kafila out=./local-session-out fleet= sites= model= concurrency=2 context=2048
prompt="The capital of France is" extra= keep=
while getopts "f:s:m:b:o:c:x:p:e:k" opt; do
  case $opt in
    f) fleet=$OPTARG ;; s) sites=$OPTARG ;; m) model=$OPTARG ;; b) bin=$OPTARG ;;
    o) out=$OPTARG ;; c) concurrency=$OPTARG ;; x) context=$OPTARG ;; p) prompt=$OPTARG ;;
    e) extra=$OPTARG ;; k) keep=1 ;;
    *) sed -n '2,40p' "$0"; exit 2 ;;
  esac
done
[ -n "$fleet" ] && [ -n "$model" ] || { echo "need -f fleet.json and -m model"; exit 2; }
[ -x "$bin" ] || { echo "no kafila binary at $bin (-b)"; exit 2; }

rm -rf "$out"; mkdir -p "$out/records"
pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; }
trap cleanup EXIT INT TERM

rv=127.0.0.1:9500
nohup "$bin" runner --session --serve-rendezvous "$rv" >"$out/rendezvous.log" 2>&1 &
pids+=($!)
sleep 1

# One line per machine: name and its flags.
# A read loop rather than mapfile, which macOS's bash 3.2 does not have.
machines=()
while IFS= read -r line; do machines+=("$line"); done < <(python3 - "$fleet" "$sites" <<'EOF'
import json, sys
fleet = json.load(open(sys.argv[1]))["machines"]
sites = sys.argv[2]
for m in fleet:
    flags = [f"--name {m['name']}"]
    if m.get("memory_gb"): flags.append(f"--simulate-memory {m['memory_gb']}")
    if m.get("bandwidth_gbps"): flags.append(f"--simulate-bandwidth {m['bandwidth_gbps']}")
    if m.get("dispatch_us"): flags.append(f"--simulate-overhead {m['dispatch_us']}")
    if m.get("rtt_ms"): flags.append(f"--simulate-rtt {m['rtt_ms']}")
    if m.get("profiled_block_us"): flags.append(f"--profile-block-us {m['profiled_block_us']}")
    if m.get("profiled_head_us"): flags.append(f"--profile-head-us {m['profiled_head_us']}")
    if m.get("site") and sites: flags.append(f"--simulate-site {m['site']} --site-latency {sites}")
    print(m["name"] + "\t" + " ".join(flags))
EOF
)
n=${#machines[@]}
[ "$n" -ge 1 ] || { echo "the fleet has no machines"; exit 1; }

port=9300
start() { # start <index> <role flags...>
  local i=$1; shift
  local name=${machines[$i]%%$'\t'*} flags=${machines[$i]#*$'\t'}
  local p=$((port + 10 * i))
  # shellcheck disable=SC2086
  OLLAMA_MODELS="$out/store-$name" nohup "$bin" runner --session "$@" --rendezvous "$rv" \
    --serve "$p" --port $((p + 1)) --record "$out/records" $flags >"$out/$name.log" 2>&1 &
  pids+=($!)
}

host=${machines[0]%%$'\t'*}
# shellcheck disable=SC2086
start 0 --host --model "$model" --members "$n" --context "$context" --concurrency "$concurrency" \
  --trace "$out/trace.ndjson" $extra
code=
for _ in $(seq 1 60); do
  code=$(grep -o "session code: [a-z0-9]*" "$out/$host.log" | awk '{print $3}' | head -1)
  [ -n "$code" ] && break
  sleep 1
done
[ -n "$code" ] || { echo "the host printed no session code"; tail -20 "$out/$host.log"; exit 1; }
for i in $(seq 1 $((n - 1))); do start "$i" --code "$code"; done
echo "session $code: $n machines, model $model"

# Serving once any node's console answers; the host's may only proxy.
ready=
for _ in $(seq 1 900); do
  for i in $(seq 0 $((n - 1))); do
    if curl -s -m 2 "127.0.0.1:$((port + 10 * i))/v1/status" >/dev/null 2>&1; then ready=$((port + 10 * i)); break; fi
  done
  [ -n "$ready" ] && break
  sleep 1
done
[ -n "$ready" ] || { echo "the session never served"; tail -20 "$out/$host.log"; exit 1; }
sleep 2

body=$(python3 -c 'import json,sys; print(json.dumps({"Prompt": sys.argv[1], "Options": {"num_predict": 24, "temperature": 0}}))' "$prompt")
curl -s -m 300 "127.0.0.1:$port/v1/completions" -d "$body" >"$out/answer.ndjson"
python3 - "$out/answer.ndjson" <<'EOF'
import json, sys
text = ""
for line in open(sys.argv[1]):
    try: text += json.loads(line).get("Content", "")
    except ValueError: pass
print("answer:", text.strip())
EOF
python3 - "$out/records" <<'EOF'
import glob, json, sys
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    r = json.load(open(f)); p = r.get("plan") or {}
    ring = [m["capability"]["name"] for m in p.get("members", [])]
    print(f"  {r['node']:<10} {r['role']:<8} ring {' '.join(ring)}  predicted {p.get('predicted_tokens_per_second', 0):.1f} tok/s")
EOF
echo "logs and records in $out"
if [ -n "$keep" ]; then echo "serving on 127.0.0.1:$port; Ctrl-C ends the session"; wait; fi
