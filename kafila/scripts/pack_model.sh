#!/bin/bash
# Package one Ollama model for a machine that cannot pull it.
#
# The MLX path needs a safetensors checkpoint, and no registry tag serves one --
# every published tag is GGUF, which routes to llama-server instead. A model
# reaches the MLX runner only by being imported locally with `ollama create
# --experimental`, which means it exists on the machine that imported it and
# nowhere else. Sending it is the only way a second machine gets it, until
# weight distribution exists (R17).
#
#   scripts/pack_model.sh qwen3-mlx:0.6b [out.tar.gz]      # on the machine that has it
#   scripts/pack_model.sh --install out.tar.gz             # on the machine that needs it
#
# Only the blobs this model references are included. The blob store is shared
# across every model, so copying the whole directory would send unrelated ones.

set -euo pipefail

STORE="${OLLAMA_MODELS:-$HOME/.ollama/models}"

pack() {
    local ref="${1:?usage: $0 <model:tag> [out.tar.gz]}"
    local name="${ref%%:*}" tag="${ref##*:}"
    [ "$name" = "$tag" ] && tag=latest

    # A locally created model sits under the default namespace even though it
    # was never on a registry, so search rather than assuming the path.
    local manifest
    manifest=$(find "$STORE/manifests" -type f -path "*/$name/$tag" | head -1)
    [ -n "$manifest" ] || { echo "no manifest for $ref under $STORE/manifests" >&2; exit 1; }

    local out="${2:-${name//\//-}-${tag}.tar.gz}"
    local rel="${manifest#$STORE/}"

    # Blob names are content addresses with the colon swapped for a dash.
    # Cleaned up explicitly rather than on an EXIT trap: the trap would fire
    # after this function returned and its local had already gone out of scope,
    # which under `set -u` fails the script after the archive was written fine.
    local list
    list=$(mktemp)
    echo "$rel" > "$list"
    python3 - "$manifest" >> "$list" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
digests = [l["digest"] for l in d.get("layers", [])]
if "config" in d:
    digests.append(d["config"]["digest"])
for x in digests:
    print("blobs/" + x.replace(":", "-"))
PY

    local n bytes
    n=$(( $(wc -l < "$list") - 1 ))
    bytes=$(cd "$STORE" && tail -n +2 "$list" | tr '\n' '\0' | xargs -0 stat -f%z 2>/dev/null | awk '{s+=$1} END {print s+0}')

    echo "packing $ref — $n blobs, $(( bytes / 1024 / 1024 )) MiB uncompressed"
    tar -czf "$out" -C "$STORE" -T "$list"
    rm -f "$list"
    echo "wrote $out ($(du -h "$out" | cut -f1))"
    echo
    echo "on the other machine:  scripts/pack_model.sh --install $(basename "$out")"
}

install_pack() {
    local archive="${1:?usage: $0 --install <archive.tar.gz>}"
    [ -f "$archive" ] || { echo "no such archive: $archive" >&2; exit 1; }

    mkdir -p "$STORE"
    tar -xzf "$archive" -C "$STORE"
    echo "installed into $STORE"
    echo
    ollama list 2>/dev/null || echo "(start the server to see it in \`ollama list\`)"
}

case "${1:-}" in
    --install) shift; install_pack "$@" ;;
    "" | -h | --help) echo "usage: $0 <model:tag> [out.tar.gz] | $0 --install <archive.tar.gz>" >&2; exit 2 ;;
    *) pack "$@" ;;
esac
