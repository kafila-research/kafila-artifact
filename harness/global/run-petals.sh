#!/bin/bash
# A private Petals swarm on the same seven machines (Table 5). Every machine
# reaches the tailnet through an HTTP proxy on localhost:1055 (tailscaled's on
# the Linux machines). The A6000 bootstraps the swarm and runs the client, so it
# serves 25 blocks to leave room for it.
source "$(dirname "$0")/fleet.env"
export TAILNET_PROXY=http://localhost:1055 HEAD_NUM_BLOCKS=25
export PETALS_FLEET="a6000:a6000:$TS_A6000:31337:/root/petals-store:/root/petals-env:cuda 5090a:5090:$TS_5090:31338:/root/petals-store:/root/petals-env:cuda 3090b:3090b:$TS_3090B:31339:/root/petals-store:/root/petals-env:cuda 4090:4090:$TS_4090:31340:/root/petals-store:/root/petals-env:cuda 3090:3090:$TS_3090:31341:/root/petals-store:/root/petals-env:cuda 5080:5080:$TS_5080:31342:/root/petals-store:/root/petals-env:cuda mac:LOCAL:$TS_MAC:31343:$MAC/petals-store:$MAC/petals-env:mps"
export OUT=$RESULTS/petals MODELS="llama-3.3-70b=unsloth/Llama-3.3-70B-Instruct" REPEATS=5 LOADS="1 4" RUN_CAP_S=600 TOKENS=64 TEMPERATURES=0 JOIN_TIMEOUT=5400 CLIENT_TIMEOUT=3600
exec "$HARNESS/petals-sweep.sh"
