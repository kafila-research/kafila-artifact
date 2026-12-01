#!/bin/bash
# Kafila with speculative decoding on Llama-3.3-70B (Tables 5 and 6): the full
# planner, every member kept, the head pinned where the session opened, and the
# ring ordered by relayed-edge count. Five sessions per cell.
source "$(dirname "$0")/fleet.env"
B=bundle=$BUNDLE
export RV FLEET_SPEC="a6000:a6000:9300:9301:/root/sweep:$B 5090:5090:9300:9301:/root/sweep:$B 3090b:3090b:9300:9301:/root/sweep:$B 4090:4090:9300:9301:/root/sweep:$B 3090:3090:9300:9301:/root/sweep:$B 5080:5080:9300:9301:/root/sweep:$B mac:LOCAL:9400:9401:$MAC/kafila-sweep:tree=$KAFILA"
export MACHINE_FLAGS="mac=--share=balanced"
export CONTEXT=4096 CONCURRENCY=4 LOADS="1 4" RUN_CAP_S=600 TOKENS=64 REPEATS=5 TEMPERATURES=0 SEED=7 INTERLEAVE=1 MIN_FREE_GB=25
export KAFILA TEMPLATE_PYTHON
export OUT=$RESULTS/kafila MODELS=${MODELS:-llama-3.3-70b} ALLOCS="${ALLOCS:-all planner pinned counted}" DRAFTER=${DRAFTER-auto}
exec "$HARNESS/planner-sweep.sh"
