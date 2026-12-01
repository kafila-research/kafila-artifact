#!/usr/bin/env bash
# Install legacy exo on a rented Linux box, as the baseline runs it.
#
#   STORE=/root/exo-store [TS_AUTHKEY=tskey-...] NAME=r4090 ./exo-provision.sh
#
# exo-explore/ex-exo pinned at e4238f9 (2025-03-21, its last code change), in a
# Python 3.12 environment at /root/exo-env, with the tinygrad commit exo pins.
# Nothing about exo is changed: on Linux it runs its tinygrad engine by default.
#
# tinygrad compiles its kernels with NVRTC. A box with only a driver has none,
# so CUDA 12.8's NVRTC comes from PyPI where the system has no libnvrtc; 12.8 is
# the first that builds for RTX 50-series cards (sm_120).
#
# With TS_AUTHKEY, the box joins your tailnet in userspace mode, since a
# container cannot create a network device: tailscaled then proxies outbound
# connections to the tailnet, and exo-sweep.sh sends exo's gRPC (and only that)
# through the proxy named in STORE/tailscale-proxy. Incoming tailnet connections
# reach local ports without a proxy. The auth key is yours to create and pass;
# it is not written anywhere.
set -euo pipefail

STORE="${STORE:-/root/exo-store}"
ENV_DIR="${ENV_DIR:-/root/exo-env}"
SRC="${SRC:-/root/ex-exo}"
COMMIT=e4238f9
mkdir -p "$STORE"

say() { printf '\n== %s\n' "$*"; }

say "system libraries"
# exo imports OpenCV, which loads the system's OpenGL and GLib libraries; a
# CUDA image has neither, and exo then dies on import with libGL.so.1 missing.
if ! ldconfig -p 2>/dev/null | grep -q "libGL.so.1"; then
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libgl1 libglib2.0-0) >/dev/null
fi

say "uv and Python 3.12"
command -v uv >/dev/null || python3 -m pip install -q --user uv
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12 >/dev/null

say "exo $COMMIT"
[ -d "$SRC/.git" ] || git clone -q https://github.com/exo-explore/ex-exo.git "$SRC"
git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q "$COMMIT"
[ -d "$ENV_DIR" ] || uv venv -q --python 3.12 "$ENV_DIR"
(cd "$SRC" && VIRTUAL_ENV="$ENV_DIR" uv pip install -q -e .)
echo "ex-exo $COMMIT" > "$STORE/exo-version"

say "NVRTC for tinygrad"
if ! ldconfig -p 2>/dev/null | grep -q libnvrtc; then
  VIRTUAL_ENV="$ENV_DIR" uv pip install -q "nvidia-cuda-nvrtc-cu12==12.8.*"
  nvrtc_dir=$("$ENV_DIR/bin/python" -c 'import nvidia.cuda_nvrtc, os; print(os.path.join(os.path.dirname(nvidia.cuda_nvrtc.__file__), "lib"))')
  # The library is found by name, so it is linked where the loader looks.
  for f in "$nvrtc_dir"/libnvrtc*.so*; do ln -sf "$f" "/usr/lib/$(basename "$f")"; done
  ln -sf "$(ls "$nvrtc_dir"/libnvrtc.so.12* | head -1)" /usr/lib/libnvrtc.so
  ldconfig 2>/dev/null || true
  echo "nvrtc 12.8 from PyPI" >> "$STORE/exo-version"
fi

say "tinygrad's PTX version for RTX 50-series"
# The one dependency patch. The pinned tinygrad picks the PTX version with a
# string comparison, "7.8" if arch >= "sm_89" else "7.5", and "sm_120" sorts
# before "sm_89", so a Blackwell card gets PTX 7.5 for target sm_120 and the
# driver rejects every kernel. The patch compares the numbers and gives sm_120
# and later PTX 8.7, the first version that has them; sm_86 still gets 7.5 and
# sm_89 7.8. Applied on every box, so the fleet runs one tinygrad.
"$ENV_DIR/bin/python" - <<'PY'
import pathlib, tinygrad
p = pathlib.Path(tinygrad.__file__).parent / "runtime/support/compiler_cuda.py"
s = p.read_text()
old = '"7.8" if self.arch >= "sm_89" else "7.5"'
new = '("8.7" if int(self.arch[3:]) >= 120 else "7.8" if int(self.arch[3:]) >= 89 else "7.5")'
if new not in s:
    assert s.count(old) == 1, "tinygrad's PTX version line is not the one this patch knows"
    p.write_text(s.replace(old, new))
print("patched", p)

# The second: the PTX renderer writes an fp16 constant with struct.pack("e"),
# which raises for a value beyond fp16's range, where the C renderer (NVRTC,
# Metal) writes it as text and the compiler rounds it to infinity. exo's Llama
# builds its attention mask from -100000000 in the model's dtype, so every
# prompt failed ("float too large to pack with e format"). numpy's fp16 gives
# the same bits for every value in range and +-inf beyond it.
p = pathlib.Path(tinygrad.__file__).parent / "renderer/ptx.py"
s = p.read_text()
old = 'if dtype == dtypes.half: return "0x%02X%02X" % tuple(struct.pack("e",x)[::-1])'
new = 'if dtype == dtypes.half: return "0x%02X%02X" % tuple(__import__("numpy").float16(x).tobytes()[::-1])'
if new not in s:
    assert s.count(old) == 1, "tinygrad's fp16 constant line is not the one this patch knows"
    p.write_text(s.replace(old, new))
print("patched", p)
PY
echo "tinygrad patched: PTX version by arch number (8.7 for sm_120+); fp16 constants beyond range render as +-inf" >> "$STORE/exo-version"
# tinygrad caches compiled kernels by their source, so PTX built before the
# patch would be served after it, still at 7.5, and still rejected.
rm -f "$HOME/.cache/tinygrad/cache.db" "$HOME/.cache/tinygrad/cache.db-shm" "$HOME/.cache/tinygrad/cache.db-wal"

say "does tinygrad compute on the GPU?"
# tinygrad's default compiles each kernel as CUDA C++ through NVRTC. On these
# images the pinned tinygrad's fp16 kernels fail to link there ("Unresolved
# extern function __half::__half(float)", with NVRTC 12.4 and 12.8 alike), and
# its PTX renderer, which writes PTX itself, computes correctly. So the default
# is tried first, PTX=1 only if it fails, and what was needed is kept in
# STORE/exo-env-vars for exo-sweep.sh to start every node with.
check='from tinygrad import Device, Tensor, dtypes
x = Tensor.ones(64, 64, dtype=dtypes.half)
v = (x @ x)[0, 0].item()
assert Device.DEFAULT in ("CUDA", "NV") and v == 64, (Device.DEFAULT, v)
print("tinygrad", Device.DEFAULT, "matmul", v)'
: > "$STORE/exo-env-vars"
if ! "$ENV_DIR/bin/python" -I -c "$check" 2>/dev/null; then
  if env PTX=1 "$ENV_DIR/bin/python" -I -c "$check"; then
    # The PTX renderer has no bf16 type, so exo cannot cast the bf16 weights to
    # fp16 as it loads them (KeyError: dtypes.bfloat16), and exo's CPU fallback
    # for that (SUPPORT_BF16=0) segfaults in this tinygrad. The node is marked
    # to be given fp16 weights instead: exo-sweep.sh seeds them with
    # exo_seed.py --fp16, the same cast done before exo loads them.
    echo "PTX=1" > "$STORE/exo-env-vars"
    touch "$STORE/needs-fp16-weights"
    echo "   the NVRTC path failed; tinygrad's PTX renderer works, so nodes run with PTX=1 and fp16 weights"
  else
    echo "tinygrad cannot compute on this GPU by either path" >&2; exit 1
  fi
fi
# fp16 weights, as the node will load them, through exo's own loading code:
# safe_load, then fix_bf16 (which leaves fp16 alone), onto the GPU.
env $(cat "$STORE/exo-env-vars") "$ENV_DIR/bin/python" -I - <<'PY' || { echo "fp16 weights do not load" >&2; exit 1; }
import json, struct, tempfile
from tinygrad import Device
from tinygrad.nn.state import safe_load
from exo.inference.tinygrad.models.llama import fix_bf16
header = json.dumps({"w": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}).encode()
path = tempfile.mktemp(suffix=".safetensors")
open(path, "wb").write(struct.pack("<Q", len(header)) + header + bytes.fromhex("003c" * 4))  # 1.0 in fp16
w = fix_bf16(safe_load(path))["w"].to(Device.DEFAULT)
assert w.numpy().tolist() == [1.0] * 4, w.numpy()
print("fp16 weights load on", Device.DEFAULT, "through exo's loader")
PY
echo "tinygrad $("$ENV_DIR/bin/python" -c 'from tinygrad import Device; print(Device.DEFAULT)') $(cat "$STORE/exo-env-vars")" >> "$STORE/exo-version"

if [ -n "${TS_AUTHKEY:-}" ]; then
  say "Tailscale, userspace"
  if ! command -v tailscaled >/dev/null; then
    ver=$(curl -fsSL "https://pkgs.tailscale.com/stable/?mode=json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["TarballsVersion"])')
    curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${ver}_amd64.tgz" | tar -xz -C /tmp
    cp "/tmp/tailscale_${ver}_amd64/tailscale" "/tmp/tailscale_${ver}_amd64/tailscaled" /usr/local/bin/
  fi
  pgrep -x tailscaled >/dev/null || nohup tailscaled --tun=userspace-networking --state="$STORE/tailscaled.state" \
    --socket="$STORE/tailscaled.sock" --outbound-http-proxy-listen=localhost:1055 > "$STORE/tailscaled.log" 2>&1 &
  sleep 3
  tailscale --socket="$STORE/tailscaled.sock" up --authkey="$TS_AUTHKEY" --hostname="${NAME:-$(hostname)}"
  echo "http://localhost:1055" > "$STORE/tailscale-proxy"
  echo "tailnet address: $(tailscale --socket="$STORE/tailscaled.sock" ip -4)"
fi

say "does exo start?"
# Importing exo is where a missing system library shows, not at install.
"$ENV_DIR/bin/exo" --help >/dev/null 2>&1 || { "$ENV_DIR/bin/exo" --help 2>&1 | tail -3; echo "exo does not start" >&2; exit 1; }
echo "   exo starts"

say "ready"
cat "$STORE/exo-version"
