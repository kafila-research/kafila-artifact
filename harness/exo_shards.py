"""Which layers exo will give each node, by exo's own code.

    exo_shards.py MODEL [TOPOLOGY_BASE64] < topology.json

Reads the topology exo's API reports (/v1/topology) and prints, for each node,
"node start end repo layers": exo's RingMemoryWeightedPartitioningStrategy and
map_partitions_to_shards, and the repository its tinygrad engine loads the
model from. exo_seed.py seeds each node with exactly those layers.
"""
import base64
import json
import sys

from exo.models import get_repo, model_cards
from exo.topology.device_capabilities import DeviceCapabilities, DeviceFlops
from exo.topology.partitioning_strategy import map_partitions_to_shards
from exo.topology.ring_memory_weighted_partitioning_strategy import RingMemoryWeightedPartitioningStrategy
from exo.topology.topology import Topology

model = sys.argv[1]
# The topology as an argument where given: an argument survives an ssh retry,
# and standard input, already read by the attempt that failed, does not.
raw = base64.b64decode(sys.argv[2]) if len(sys.argv) > 2 else sys.stdin.read()
nodes = json.loads(raw).get("nodes") or {}
topo = Topology()
for nid, caps in nodes.items():
    flops = caps.get("flops") or {}
    topo.update_node(nid, DeviceCapabilities(model=caps.get("model", ""), chip=caps.get("chip", ""),
                                             memory=caps.get("memory", 0),
                                             flops=DeviceFlops(fp32=flops.get("fp32", 0), fp16=flops.get("fp16", 0), int8=flops.get("int8", 0))))
partitions = RingMemoryWeightedPartitioningStrategy().partition(topo)
layers = model_cards[model]["layers"]
repo = get_repo(model, "TinygradDynamicShardInferenceEngine")
for p, s in zip(partitions, map_partitions_to_shards(partitions, layers, model)):
    print(p.node_id, s.start_layer, s.end_layer, repo, layers)
