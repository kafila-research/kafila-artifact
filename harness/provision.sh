#!/usr/bin/env bash
# Take a freshly rented GPU box to a Kafila that is known to work.
#
#   ./provision.sh kafila-linux-cuda.tar.zst [install-dir]
#
# Unpacks the bundle, then checks the things that actually go wrong, before any
# of them can go wrong quietly:
#
#   1. no GPU visible            -- the box was billed but nothing is attached
#   2. driver older than the      -- the bundle's CUDA runtime will not load, and
#      bundle's CUDA runtime         the failure reads like a missing library
#   3. the GPU's architecture     -- there is no PTX in the build, so a card the
#      is not in the build           build does not name will not run it at all
#   4. MLX loads but cannot       -- it compiles kernels while it runs and needs
#      compile a kernel              headers, which a machine with only a driver
#                                    does not otherwise have
#
# The fourth is why this ends by generating a token rather than by printing a
# version. Nothing short of running the thing distinguishes "installed" from
# "installed and able to compute", and on this project both a missing cuDNN and
# a missing header have failed in ways that looked like something else.
#
# Everything it runs writes to $LOGDIR, which is not a temporary directory and
# is not cleaned up. A previous version put those logs in mktemp -d and deleted
# them from an EXIT trap, which meant that when the smoke test failed there was
# nothing left to say why -- and because the script also died with its ssh
# session, it took the evidence with it every time.
set -uo pipefail

BUNDLE="${1:?usage: provision.sh <bundle.tar.zst> [install-dir]}"
DEST="${2:-$HOME/kafila}"
LOGDIR="${LOGDIR:-$DEST-logs}"

mkdir -p "$LOGDIR"

say()  { printf '\n== %s\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die()  { printf '\nFAILED: %s\n' "$*" >&2; printf 'logs are in %s\n' "$LOGDIR" >&2; exit 1; }

say "GPU"
command -v nvidia-smi >/dev/null 2>&1 || die "no nvidia-smi: this box has no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader \
  | sed 's/^/   /' || die "nvidia-smi cannot talk to a GPU"

DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "${DRIVER:-0}" -ge 525 ] 2>/dev/null \
  || die "driver $DRIVER is too old for the CUDA 12 runtime in this bundle (need 525+)"

say "unpacking to $DEST"
rm -rf "$DEST"
mkdir -p "$(dirname "$DEST")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
case "$BUNDLE" in
  *.zst) command -v zstd >/dev/null 2>&1 || die "bundle is zstd but zstd is not installed"
         zstd -dc "$BUNDLE" | tar -C "$TMP" --no-same-owner -xf - || die "could not unpack $BUNDLE" ;;
  *.gz)  tar -C "$TMP" --no-same-owner -xzf "$BUNDLE" || die "could not unpack $BUNDLE" ;;
  *)     die "unrecognised bundle format: $BUNDLE" ;;
esac
mv "$TMP/kafila" "$DEST"
sed 's/^/   /' "$DEST/BUNDLE" 2>/dev/null

BIN="$DEST/bin/kafila"
[ -x "$BIN" ] || die "no binary at $BIN"

MLXDIR="$(ls -d "$DEST"/lib/ollama/mlx_cuda_* 2>/dev/null | sort -r | head -1)"
[ -n "$MLXDIR" ] || die "the bundle carries no CUDA MLX build"

say "checking this GPU is one the build knows"
# There is no PTX in the build, so a card whose architecture is absent cannot
# JIT its way out of it: the runner reports no GPU at all. Better to say which
# card and which architectures than to let that be discovered later.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
if command -v cuobjdump >/dev/null 2>&1; then
  HAVE=$(cuobjdump --list-elf "$MLXDIR/libmlx.so" 2>/dev/null | grep -oE 'sm_[0-9]+' | sort -u | tr '\n' ' ')
  note "this GPU is sm_${CAP}; the build carries ${HAVE:-nothing legible}"
  case " $HAVE " in
    *" sm_${CAP} "*) : ;;
    *) [ -n "$HAVE" ] && die "sm_${CAP} is not in this build; rebuild MLX with it in CMAKE_CUDA_ARCHITECTURES" ;;
  esac
else
  note "this GPU is sm_${CAP} (no cuobjdump here to check the build against it)"
fi

say "checking the bundle can compile a kernel without a CUDA toolkit"
for f in include/cuda_runtime.h include/cuda/std/tuple; do
  [ -e "$MLXDIR/$f" ] || die "the bundle has no $f, so MLX cannot compile a kernel on a machine with only a driver — rebuild it with a bundle.sh that links the cccl headers"
done
ls "$MLXDIR"/libnvrtc-builtins.so.* >/dev/null 2>&1 \
  || die "the bundle has no libnvrtc-builtins, which NVRTC needs to compile anything"
note "headers and NVRTC present"

say "smoke test: a small model fetched and run, two shards where the card allows"
note "logs in $LOGDIR"

# Both shards run on the one GPU this box has, and a kafila process holds a
# large MLX pool before it has loaded anything at all: measured idle, waiting
# for a member, with no model fetched, an A6000 holds 6.7 of its 49 GB and an
# RTX 4090 holds 13.1 of its 24. The startup benchmark is what leaves it there.
# It doubles its round count until a run takes 40 ms and each round retains its
# output, so the faster the card the more rounds it runs and the more it keeps.
# That is why the figure tracks card speed rather than card size, and why the
# small fast cards are exactly the ones that cannot hold two processes.
#
# So two shards is attempted, not required. cl015 panicked here inside
# MatmulThroughput, before a single shard had been fetched, while nvidia-smi
# reported the card idle with 24 GB free; cl004 passed the same test on the
# same size of card. Neither outcome said anything about whether the install
# works. A second process that cannot get memory is a fact about running the
# provisioning test on one GPU, and a single-member session still answers what
# this test is for: MLX loads, compiles a kernel, holds blocks, and generates.
#
# The fallback keys on that specific failure rather than on a memory threshold,
# because the pool follows speed as much as capacity and no threshold in GB
# gets both a 24 GB 4090 and a 48 GB A6000 right.

export KAFILA_FETCH_WORKERS="${KAFILA_FETCH_WORKERS:-16}"

# The loader reads LD_LIBRARY_PATH once, when the process starts, so it has to
# be in the environment before exec rather than set from inside the program.
# MLX itself is fine either way -- it is opened by explicit path -- but cuDNN
# dlopens its own engine libraries by name, and without this it finds none of
# them and reports "No valid execution plans built" on the first attention,
# which reads like a hardware incompatibility rather than a search path.
export LD_LIBRARY_PATH="$MLXDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME="${CUDA_HOME:-$MLXDIR}"

# One attention kernel across the whole fleet.
#
# MLX prefers cuDNN's fused attention on compute capability 8.0 and above, and
# falls back to its own kernel otherwise. The two do not agree: on an A6000,
# same model and seed at temperature zero, they diverge after about six tokens
# and each is deterministic in itself. A fleet where some machines take one path
# and some the other would show differences between member counts that have
# nothing to do with sharding, which is exactly the comparison being made.
#
# It cannot be made uniform the other way. cuDNN is NVIDIA's, and the Mac is on
# Metal, so the fleet can agree only on the kernel every backend has.
#
# Measured cost of choosing it: none. 64 tokens of decode ran at 113-121 tok/s
# with cuDNN and 114-116 without -- the same within noise, because decode at
# batch one is bound by reading weights rather than by attention arithmetic. At
# long context that would not be safe to assume and should be measured again.
export MLX_CUDA_USE_CUDNN_SDPA="${MLX_CUDA_USE_CUDNN_SDPA:-0}"
STORE="$DEST-store"
rm -rf "$STORE"; mkdir -p "$STORE/a" "$STORE/b"

# Every process detached, so a dropped ssh session leaves them running rather
# than killing the thing being tested.
start() { setsid nohup env "$@" > /dev/null 2>&1 < /dev/null & }

# Returns 0 when the ring formed, 2 when a second process could not get memory
# and there is a smaller test worth trying, 1 when it simply never formed.
smoke() {
  local members="$1" i
  pkill -x kafila 2>/dev/null; sleep 1
  rm -rf "$STORE"; mkdir -p "$STORE/a" "$STORE/b"
  : > "$LOGDIR/host.log"; : > "$LOGDIR/member.log"

  setsid nohup "$BIN" runner --session --serve-rendezvous 127.0.0.1:9500 \
    > "$LOGDIR/rendezvous.log" 2>&1 < /dev/null &
  sleep 3
  grep -q "rendezvous listening" "$LOGDIR/rendezvous.log" 2>/dev/null \
    || { tail -3 "$LOGDIR/rendezvous.log"; die "the rendezvous did not start"; }

  # A short context and one request: this checks the install computes, and a
  # card that can hold only one test process must still fit the whole model,
  # which at the model's 40960-token maximum for four requests it cannot.
  #
  # --membership all: the check is that the ring splits and computes across
  # two processes. Left to choose, the planner gives a fast card the whole
  # small model and leaves the other process observing, which is right for a
  # session and fails a check that waits for two members (an RTX 5090 and a
  # 5080 did, on a first provisioning).
  setsid nohup env OLLAMA_MODELS="$STORE/a" "$BIN" runner --session --host \
    --model qwen3-0.6b --members "$members" --rendezvous 127.0.0.1:9500 \
    --serve 9300 --port 9301 --name smoke-a --record off \
    --context 2048 --concurrency 1 --membership all \
    > "$LOGDIR/host.log" 2>&1 < /dev/null &

  CODE=""
  for _ in $(seq 1 40); do
    CODE=$(grep -a 'session code' "$LOGDIR/host.log" 2>/dev/null | awk '{print $3}' | head -1)
    [ -n "$CODE" ] && break
    grep -aqi panic "$LOGDIR/host.log" 2>/dev/null && break
    sleep 2
  done
  [ -n "$CODE" ] || { grep -a -m1 -A3 '^panic' "$LOGDIR/host.log" 2>/dev/null || tail -5 "$LOGDIR/host.log"; die "the host never opened a session"; }
  note "session $CODE"

  if [ "$members" -gt 1 ]; then
    setsid nohup env OLLAMA_MODELS="$STORE/b" "$BIN" runner --session \
      --rendezvous 127.0.0.1:9500 --code "$CODE" \
      --serve 9310 --port 9311 --name smoke-b --record off \
      > "$LOGDIR/member.log" 2>&1 < /dev/null &
  fi

  # Fetching is the long part and it is worth watching rather than waiting on in
  # silence: on a slow link a 600 MB shard is minutes, and a stalled fetch and a
  # slow one look identical without a number.
  for i in $(seq 1 120); do
    grep -qa 'ring head ready' "$LOGDIR/host.log" 2>/dev/null && return 0
    if grep -aqi 'out of memory' "$LOGDIR"/*.log 2>/dev/null && [ "$members" -gt 1 ]; then
      return 2
    fi
    if grep -aqi panic "$LOGDIR"/*.log 2>/dev/null; then
      grep -a -m1 -A4 '^panic' "$LOGDIR"/*.log; die "a node panicked"
    fi
    if [ $((i % 10)) -eq 0 ]; then
      note "$(du -sh "$STORE" 2>/dev/null | cut -f1) fetched, still forming..."
    fi
    sleep 5
  done
  return 1
}

SHARDS=2
smoke 2; rc=$?
if [ "$rc" -eq 2 ]; then
  note "a second process could not get memory on this card; the install is not"
  note "implicated. Retrying the same checks as a single member."
  SHARDS=1
  smoke 1; rc=$?
fi
[ "$rc" -eq 0 ] || { tail -5 "$LOGDIR/host.log"; die "the ring never formed"; }

grep -ha 'device measured' "$LOGDIR/host.log" | sed 's/.*msg=/   /' | head -1
grep -ha 'planned stage' "$LOGDIR/host.log" | sed 's/.*member=/   /' | cut -c1-64

sleep 3
OUT=$(curl -s --max-time 180 -X POST http://127.0.0.1:9300/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"Prompt":"The capital of France is","Options":{"num_predict":8,"temperature":0,"seed":7}}' \
  | python3 -c "
import sys,json
out=[]
for l in sys.stdin:
    l=l.strip()
    if l:
        try: out.append(json.loads(l).get('Content',''))
        except Exception: pass
print(''.join(out))")

if [ -z "$OUT" ]; then
  grep -a -m1 -A4 '^panic' "$LOGDIR"/*.log 2>/dev/null
  die "the ring formed but produced nothing"
fi
note "generated: $OUT"

pkill -x kafila 2>/dev/null
say "ready"
[ "$SHARDS" -eq 1 ] \
  && note "checked as one shard: this card could not hold two test processes" \
  || note "checked as two shards on one GPU"
note "binary   $BIN"
note "logs     $LOGDIR"
note "PATH     export PATH=$DEST/bin:\$PATH"
