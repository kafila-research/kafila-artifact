#!/bin/bash
# Legacy exo on the same seven machines (Table 5). Requests go to the node exo
# makes the head of its ring. One measured run per session, capped at 600 s and
# measured over the tokens it produced, then a one- and a four-client test.
source "$(dirname "$0")/fleet.env"
export EXO_FLEET="a6000:a6000:$TS_A6000:50051:52415:/root/exo-store 5090a:5090:$TS_5090:50051:52415:/root/exo-store 3090b:3090b:$TS_3090B:50051:52415:/root/exo-store 4090:4090:$TS_4090:50051:52415:/root/exo-store 3090:3090:$TS_3090:50051:52415:/root/exo-store 5080:5080:$TS_5080:50051:52415:/root/exo-store mac:LOCAL:$TS_MAC:50051:52415:$MAC/exo-store:$MAC/exo-env"
export OUT=$RESULTS/exo MODELS=llama-3.3-70b REPEATS=1 LOADS="1 4" RUN_CAP_S=600 TOKENS=64 TEMPERATURES=0 FORM_TIMEOUT=600 WARM_TIMEOUT=7200 SESSION_RETRIES=3
exec "$HARNESS/exo-sweep.sh"
