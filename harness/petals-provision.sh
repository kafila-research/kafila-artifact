#!/usr/bin/env bash
# Install Petals on a rented Linux box, as the baseline runs it.
#
#   ./petals-provision.sh
#
# bigscience-workshop/petals at 22afba6 (main, 2.3.0.dev2, August 2024): the
# last release, 2.2.0 (2023), pins a transformers that predates Llama 3.1's
# rope scaling and cannot load Llama-3.3-70B. Python 3.11 at /root/petals-env,
# PyTorch 2.7.1 built for CUDA 12.8, the oldest that runs on RTX 50-series
# cards, and Petals' own pins for everything else.
#
# hivemind builds with pkg_resources, which current setuptools no longer has,
# so builds are held to setuptools below 70. One thing about Petals is changed:
# it fetches only its blocks' tensors (below).
set -euo pipefail

ENV_DIR="${ENV_DIR:-/root/petals-env}"
SRC="${SRC:-/root/petals}"
COMMIT=22afba6

say() { printf '\n== %s\n' "$*"; }

say "a C compiler"
# Triton, which bitsandbytes imports, compiles a small driver stub with the
# system C compiler the first time it loads; some images have none.
command -v gcc >/dev/null || command -v cc >/dev/null || {
  export DEBIAN_FRONTEND=noninteractive
  apt-get install -y -qq gcc >/dev/null 2>&1 || { apt-get update -qq >/dev/null && apt-get install -y -qq gcc >/dev/null; }
}

say "uv and Python 3.11"
command -v uv >/dev/null || python3 -m pip install -q --user uv
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11 >/dev/null

say "Petals $COMMIT"
[ -d "$SRC/.git" ] || git clone -q https://github.com/bigscience-workshop/petals.git "$SRC"
git -C "$SRC" fetch -q origin && git -C "$SRC" checkout -q "$COMMIT"
[ -d "$ENV_DIR" ] || uv venv -q --python 3.11 "$ENV_DIR"
VIRTUAL_ENV="$ENV_DIR" uv pip install -q "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
echo "setuptools<70" > /tmp/petals-build-constraints.txt
(cd "$SRC" && VIRTUAL_ENV="$ENV_DIR" uv pip install -q --build-constraint /tmp/petals-build-constraints.txt -e .)
# The one dependency change. Petals pins bitsandbytes 0.41.1, which has no
# CUDA 12.8 build and imports triton.ops, gone since Triton 3 (what PyTorch 2.7
# ships), so on a CUDA box Petals cannot even start. Petals uses bitsandbytes
# only to quantize, which these runs turn off; 0.45.5 imports cleanly and is
# installed in its place, with nothing else changed.
VIRTUAL_ENV="$ENV_DIR" uv pip install -q --no-deps "bitsandbytes==0.45.5"

say "Petals fetches only its blocks' tensors"
# The one change to Petals. A server fetches every 5 GB checkpoint file that
# holds any of its blocks, whole; petals_block_fetch.py, installed as
# petals.server.block_fetch, fetches only the block's own tensors by HTTP
# range, as Kafila fetches its blocks, and Petals loads them as it would have
# loaded them from the whole file. Which blocks a server takes and how it
# serves them are unchanged. petals_block_fetch.py is read from beside this
# script, or from BLOCK_FETCH.
BLOCK_FETCH="${BLOCK_FETCH:-$(dirname "$0")/petals_block_fetch.py}"
"$ENV_DIR/bin/python" -I - "$BLOCK_FETCH" <<'PY2'
import pathlib, shutil, sys
import petals.server
d = pathlib.Path(petals.server.__file__).parent
shutil.copy(sys.argv[1], d / "block_fetch.py")
p = d / "from_pretrained.py"
s = p.read_text()
old = """            with allow_cache_writes(cache_dir):
                url = hf_hub_url(model_name, filename, revision=revision)
"""
new = """            with allow_cache_writes(cache_dir):
                if block_prefix is not None:  # only this block's tensors, by range (block_fetch.py)
                    from petals.server.block_fetch import fetch_block

                    path = fetch_block(model_name, filename, block_prefix, revision=revision, token=token,
                                       cache_dir=cache_dir, max_disk_space=max_disk_space)
                    return _load_state_dict_from_local_file(path, block_prefix=block_prefix)
                url = hf_hub_url(model_name, filename, revision=revision)
"""
if new not in s:
    assert s.count(old) == 1, "Petals' download step is not the one this patch knows"
    p.write_text(s.replace(old, new))
print("patched", p)
PY2

say "does PyTorch see the GPU?"
"$ENV_DIR/bin/python" -I - <<'PY'
import importlib.metadata as m
import torch
assert torch.cuda.is_available(), "PyTorch cannot see a CUDA device"
print(torch.cuda.get_device_name(0), "compute", torch.cuda.get_device_capability(0))
x = torch.ones(64, 64, dtype=torch.float16, device="cuda")
print("matmul:", (x @ x)[0, 0].item())
print(*(f"{p} {m.version(p)}" for p in ("petals", "torch", "transformers", "hivemind", "bitsandbytes")))
from petals.utils.convert_block import convert_block  # imports bitsandbytes, as a server does
PY
say "ready"
