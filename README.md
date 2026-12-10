# Kafila: artifact

Source code, experiment scripts and recorded results for the paper
*Kafila: Serving Large Language Models on a Trusted Set of Heterogeneous
Commodity Machines*.

## Directory structure

```
kafila/            Kafila source at commit 3fc792c (used for the Global fleet)
kafila-qwen3/      Kafila source at commit fb40395 (used for the Qwen3 fleets
                   and the NAT emulation)
harness/           scripts that provision machines, run each system and
                   record results
  global/          run scripts and fleet template for the Global fleet
  circuit/         per-token timing tool used by the sweeps
  rvcheck/         rendezvous reachability check
nat-emulation/     NAT traversal tests under Tailscale's natlab
analysis/          scripts that rebuild the paper's tables and figures
data/
  qwen3/           results from the LAN, US Central and intercontinental fleets
  global/          results from the Global fleet for Kafila, Petals and exo
```

Both Kafila snapshots carry one change made after the experiments:
`x/cluster/session/partition.go` now gives spare blocks to the fastest stages
instead of to the earliest stages in ring order. This keeps the bottleneck and
lowers the total compute per trip. None of the recorded planner sessions had
spare blocks at the chosen bound, so the recorded results are unaffected.

Each result folder holds one JSON file per session
(`<model>_k<members>_<division>_s<n>.json`), a trace per session, the logs of
every machine, and a `provenance.json` with the commits and settings used.

## Setup

### Requirements

- Go 1.26 or later
- Python 3.10 or later, with `matplotlib`
- For running Kafila on Linux: an NVIDIA GPU with driver 525 or later
- For running Kafila on macOS: Apple silicon

### Build Kafila

```
cd kafila
go build .
```

On Linux, Kafila needs MLX built for CUDA. `harness/bundle.sh` packages a
working build with its CUDA libraries, and `harness/provision.sh` installs it
on a machine that has only the driver.

### Build the rendezvous server

```
CGO_ENABLED=0 go install github.com/kafila-research/protocol/cmd/rendezvous@v0.7.2
```

`harness/rendezvous-deploy.sh <user>@<host>` installs it as a service on a
Linux host.

### Rebuild the paper's results

```
python3 analysis/qwen3_table.py          # block placement on the Qwen3 fleets
python3 analysis/concurrency_figure.py   # four-user gain against network overhead
python3 analysis/global_tables.py        # Global fleet: Kafila, Petals and exo
cd nat-emulation && go test -v -run ClassPair   # NAT class-pair outcomes
```

### Run the experiments

Kafila sweeps run with `harness/planner-sweep.sh`, which reaches every machine
over ssh. Set `FLEET_SPEC` to the machines and `RV` to the rendezvous address.
Petals and exo run with `harness/petals-sweep.sh` and `harness/exo-sweep.sh`,
and are installed by `harness/petals-provision.sh` and
`harness/exo-provision.sh`.

For the Global fleet, copy `harness/global/fleet.env.example` to
`harness/global/fleet.env`, fill it in, and run the scripts in
`harness/global/`. For the Qwen3 fleets, each result folder's
`provenance.json` lists the fleet and settings to repeat a run.

## Citation

```
@misc{rangwala2026kafila,
  title         = {Kafila: Serving Large Language Models on a Trusted Set of
                   Heterogeneous Commodity Machines},
  author        = {Murtaza Rangwala and Richard O. Sinnott and Rajkumar Buyya},
  year          = {2026},
  eprint        = {2609.34045},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2609.34045}
}
```

## License

See [LICENSE.md](LICENSE.md).
