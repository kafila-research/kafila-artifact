#!/bin/bash
# Kafila without speculative decoding on Llama-3.3-70B (Table 5, lower rows):
# uniform, memory-proportional, bandwidth-proportional, the planner, and a
# single member. One session per cell.
source "$(dirname "$0")/fleet.env"
B=bundle=$BUNDLE
export RV FLEET_SPEC="a6000:a6000:9300:9301:/root/sweep:$B 5090:5090:9300:9301:/root/sweep:$B 3090b:3090b:9300:9301:/root/sweep:$B 4090:4090:9300:9301:/root/sweep:$B 3090:3090:9300:9301:/root/sweep:$B 5080:5080:9300:9301:/root/sweep:$B mac:LOCAL:9400:9401:$MAC/kafila-sweep:tree=$KAFILA"
export MACHINE_FLAGS="mac=--share=balanced"
export CONTEXT=4096 CONCURRENCY=4 LOADS="1 4" RUN_CAP_S=600 TOKENS=64 REPEATS=5 TEMPERATURES=0 SEED=7 INTERLEAVE=1 MIN_FREE_GB=25
export KAFILA TEMPLATE_PYTHON
export OUT=$RESULTS/kafila-nodraft MODELS=${MODELS:-llama-3.3-70b} ALLOCS="${ALLOCS:-even memory bandwidth planner single}" DRAFTER=
export SESSIONS=1
exec "$HARNESS/planner-sweep.sh"
