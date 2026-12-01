#!/usr/bin/env bash
# Make a Kafila that runs on a rented GPU without building anything there.
#
#   ./bundle.sh [/path/to/Kafila] [out.tar.zst]
#
# Run this on a machine where Kafila already works on CUDA -- the point is to
# copy a build that is known good, not to make a new one. Building MLX from
# source takes tens of minutes and needs a toolchain; a rented box is billed by
# the hour and starts with neither.
#
# What travels is the binary and the MLX libraries beside it, including the
# bundled CUDA runtime and cuDNN. Only the *driver* comes from the host, so the
# bundle runs anywhere the driver is new enough for the CUDA version inside it
# (check_driver in provision.sh checks that, rather than finding out by
# segfault).
#
# The layout is bin/ and lib/, because that is where the runner looks on Linux:
# exe_dir/../lib/ollama (x/mlxrunner/mlx/dynamic.go). Anything else and it
# searches, fails to find MLX, and reports something that reads like a missing
# GPU.
set -euo pipefail

SRC="${1:-$HOME/projects/Kafila}"
OUT="${2:-$PWD/kafila-linux-cuda.tar.zst}"

[ -d "$SRC" ] || { echo "no source tree at $SRC" >&2; exit 1; }

BIN="$SRC/kafila"

# Built here, with the commit stamped into it, rather than shipping whatever
# binary is lying in the tree. Go does not stamp a VCS revision into this
# build, so an unstamped binary reports version 0.0.0 and every record it
# writes names no build at all. SKIP_BUILD=1 ships the existing binary as is.
VERSION="$(git -C "$SRC" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$SRC" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
  VERSION="$VERSION-dirty"
  echo "  WARNING: $SRC has uncommitted changes; the bundle is stamped $VERSION" >&2
fi
if [ "${SKIP_BUILD:-}" != 1 ]; then
  command -v go >/dev/null || { echo "no go on PATH to build with (SKIP_BUILD=1 ships $BIN as it is)" >&2; exit 1; }
  echo "  building $VERSION"
  (cd "$SRC" && go build -ldflags "-X github.com/ollama/ollama/version.Version=$VERSION" -o kafila .) || exit 1
fi
[ -x "$BIN" ] || { echo "no binary at $BIN" >&2; exit 1; }

# The MLX build to carry. There may be several variants; take the CUDA ones,
# highest version first, and refuse rather than guess if there are none.
#
# A tree can hold the same variant in more than one place -- build/mlx_cuda_v13
# beside build/lib/ollama/mlx_cuda_v13 -- so take one directory per variant
# name. The one under lib/ollama is preferred because that is the layout the
# runner searches, making it the copy known to be the one in use. A directory
# without libmlx.so is a build that did not finish and is skipped rather than
# shipped, since it would install cleanly and fail at load.
declare -A PICKED=()
while IFS= read -r d; do
  [ -f "$d/libmlx.so" ] || { echo "  skipping $d (no libmlx.so)"; continue; }
  name="$(basename "$d")"
  case "$d" in
    */lib/ollama/*) PICKED["$name"]="$d" ;;                       # preferred
    *)              [ -n "${PICKED[$name]:-}" ] || PICKED["$name"]="$d" ;;
  esac
done < <(find -H "$SRC/build" -maxdepth 4 -type d -name 'mlx_cuda_*' 2>/dev/null | sort -r)

VARIANTS=("${PICKED[@]}")
[ ${#VARIANTS[@]} -gt 0 ] || { echo "no usable mlx_cuda_* build under $SRC/build -- this tree has no CUDA MLX" >&2; exit 1; }

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/kafila/bin" "$STAGE/kafila/lib/ollama"

cp "$BIN" "$STAGE/kafila/bin/kafila"
# What the bundle is, readable on the box without running anything.
{
  echo "version $VERSION"
  echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
  echo "go $(go version 2>/dev/null | awk '{print $3}')"
} > "$STAGE/kafila/VERSION"
for v in "${VARIANTS[@]}"; do
  echo "  carrying $(basename "$v")"
  cp -a "$v" "$STAGE/kafila/lib/ollama/"
done

# MLX compiles kernels while it runs, so the headers travel with the libraries
# and have to sit where the compiler will look. CCCL ships its own tree --
# include/cccl/cuda/std/... -- but a kernel writes `#include <cuda/std/tuple>`,
# which resolves against include/. On a machine with a CUDA toolkit the system
# copy fills the gap and nothing looks wrong; on a machine with only a driver,
# the first token fails with "cannot open source file cuda/std/tuple".
#
# Relative links, so the bundle can be unpacked anywhere.
for d in "$STAGE/kafila/lib/ollama"/*/; do
  inc="$d/include"
  [ -d "$inc/cccl" ] || continue
  for lib in cuda cub nv thrust; do
    [ -d "$inc/cccl/$lib" ] || continue
    ln -sfn "cccl/$lib" "$inc/$lib"
  done
  echo "  linked cccl headers into $(basename "$d")/include"
done

# Carry the libraries the MLX build itself depends on.
#
# ldd on the build machine cannot find this gap, which is why it went unnoticed:
# a dependency installed system-wide there resolves silently, and is simply
# absent on a box that has only a driver. libgfortran was bundled; libquadmath,
# which libgfortran itself needs, was not -- so MLX loaded on the machine it was
# built on and failed everywhere else.
#
# The rule is that anything outside a minimal base system travels. The base is
# what every Linux has: the C library and the compiler runtimes that come with
# it. Everything else is this build's business to carry.
BASE='ld-linux|libc\.so|libm\.so|libdl\.so|librt\.so|libpthread\.so|libutil\.so|libresolv\.so|libstdc\+\+|libgcc_s'

# Never carried, whatever ldd says. These belong to the machine, not to the
# build, and taking a copy is worse than leaving them out:
#
#   libcuda, libnvidia-*  the driver's own user-space half. It has to match the
#                         kernel module on the host, and a bundled copy from a
#                         different driver silently misbehaves rather than
#                         failing -- allocations return out-of-memory on an
#                         empty card, safetensors load as zero tensors, and the
#                         bandwidth probe reports nothing at all.
#   libz, libssl, ...     ordinary system libraries the host already has, where
#                         overriding the host's copy gains nothing.
HOSTS_OWN='libcuda\.|libnvidia|libnvcuvid|libz\.so|libssl|libcrypto'

for d in "$STAGE/kafila/lib/ollama"/*/; do
  carried=0
  # Resolve with the staged directory on the path, as the target will, and
  # collect anything that resolves from somewhere else.
  for lib in $(LD_LIBRARY_PATH="$d" ldd "$d"/*.so "$d"/*.so.* 2>/dev/null \
               | awk '/=> \//{print $3}' | sort -u); do
    case "$lib" in "$d"*) continue ;; esac              # already ours
    base="$(basename "$lib")"
    echo "$base" | grep -qE "$BASE" && continue          # every Linux has it
    if echo "$base" | grep -qE "$HOSTS_OWN"; then
      echo "  leaving $base to the host"
      continue
    fi
    [ -e "$d/$base" ] && continue                        # already carried
    cp -L "$lib" "$d/$base" 2>/dev/null && carried=$((carried + 1))
  done
  if [ "$carried" -gt 0 ]; then
    echo "  carried $carried more libraries into $(basename "$d")"
  fi
done

# Say plainly whether what is being shipped can run on a machine that has
# nothing but a driver, since that is the whole claim of a bundle.
for d in "$STAGE/kafila/lib/ollama"/*/; do
  miss=""
  [ -f "$d/include/cuda_runtime.h" ] || miss="$miss cuda_runtime.h"
  [ -f "$d/include/cuda/std/tuple" ] || miss="$miss cuda/std/tuple"
  ls "$d"/libnvrtc-builtins.so.* >/dev/null 2>&1 || miss="$miss libnvrtc-builtins"
  unresolved=$(LD_LIBRARY_PATH="$d" ldd "$d"/*.so "$d"/*.so.* 2>/dev/null | grep -c 'not found' || true)
  if [ "${unresolved:-0}" -gt 0 ]; then
    miss="$miss $unresolved-unresolved-libraries"
  fi
  if [ -n "$miss" ]; then
    echo "  WARNING: $(basename "$d") is missing:$miss" >&2
    echo "           it will run only where those are already installed" >&2
  fi
done

# The GPU architectures MLX was compiled for. A card whose architecture is
# missing falls back to JIT from PTX where it can, slowly, or fails at the first
# kernel where it cannot, and the rented fleet mixes RTX 30 (sm_86), RTX 40
# (sm_89) and RTX 50 (sm_120) cards. Checked where cuobjdump can say.
REQUIRED_ARCHS="${REQUIRED_ARCHS:-86 89 120}"
if command -v cuobjdump >/dev/null 2>&1; then
  for d in "$STAGE/kafila/lib/ollama"/*/; do
    [ -f "$d/libmlx.so" ] || continue
    have=$(cuobjdump --list-elf "$d/libmlx.so" 2>/dev/null | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')
    for a in $REQUIRED_ARCHS; do
      case " $have " in
        *" sm_$a "*) ;;
        *) echo "  WARNING: $(basename "$d") has no sm_$a code (it has: ${have:-none})" >&2 ;;
      esac
    done
  done
else
  echo "  no cuobjdump; not checking which GPU architectures MLX was built for" >&2
fi

# zstd if it is there, gzip if not: a bundle that cannot be made is worse than
# one that is bigger than it needed to be.
if command -v zstd >/dev/null 2>&1; then
  tar -C "$STAGE" -cf - kafila | zstd -T0 -3 -o "$OUT" -f
else
  OUT="${OUT%.zst}.gz"
  echo "  no zstd; writing gzip instead" >&2
  tar -C "$STAGE" -czf "$OUT" kafila
fi

echo
echo "wrote $OUT  ($(du -h "$OUT" | cut -f1))"
echo "copy it to each box and run provision.sh there."
