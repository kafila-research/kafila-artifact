# Kafila: artifact

This repository holds the code, data and scripts behind the evaluation in the
Kafila paper (citation to follow). Kafila serves a large language model across
a small, invited group of heterogeneous machines that sit behind different
NATs. It forms the group through a rendezvous server, plans how the model is
divided across the members, and runs the model as a pipeline around a ring.

## Contents

| Path | What it is |
|---|---|
| `kafila/` | Kafila source at commit `3fc792c`, used for the Global fleet (Llama-3.3-70B) |
| `kafila-qwen3/` | Kafila source at commit `fb40395`, used for the three Qwen3 fleets and the NAT emulation |
| `harness/` | Scripts that provision rented machines, run each system and record the results |
| `harness/global/` | The settings for the Global fleet runs of Kafila, Petals and exo |
| `nat-emulation/` | The NAT class-pair tests behind Table 3 |
| `analysis/` | Scripts that rebuild the paper's tables and figure from `data/` |
| `data/qwen3/` | Results from the LAN, US Central and intercontinental fleets |
| `data/global/` | Results from the Global fleet for Kafila, Petals and exo |

Kafila is built on [Ollama](https://github.com/ollama/ollama). Both snapshots
are the complete source tree at their commit, so each builds on its own. The
rendezvous server is the standalone one from
[kafila-research/protocol](https://github.com/kafila-research/protocol), version
v0.7.2.

## Where each result comes from

| In the paper | Data | How to rebuild it |
|---|---|---|
| Table 2, Kafila against uniform and memory-proportional division | `data/qwen3/` | `python3 analysis/qwen3_table.py` |
| Fig. 3, four-user gain against network overhead | `data/qwen3/` | `python3 analysis/concurrency_figure.py` |
| Table 3, NAT class-pair outcomes | produced by the test | `cd nat-emulation && go test -v -run ClassPair` |
| Table 5, Kafila, Petals and exo on Llama-3.3-70B | `data/global/` | `python3 analysis/global_tables.py` |
| Table 6, one planner decision changed at a time | `data/global/kafila/` | `python3 analysis/global_tables.py` |
| Section 7.1, relayed edges on each fleet | `edges` in each session's JSON | read directly |
| Supplementary Table S2, each device's share | `stages` in each session's JSON | read directly |

The analysis scripts need Python 3.10 or later and matplotlib. They reproduce
Table 2 and Fig. 3 exactly. The NAT test needs Go 1.26 and takes about 75
seconds.

## Building Kafila

On a Mac with Apple silicon:

```
cd kafila
go build .
```

Kafila runs the model with MLX. On Linux with an NVIDIA GPU it needs MLX built
for CUDA. `harness/bundle.sh` packs a working build, together with the CUDA
runtime and cuDNN it links, so that `harness/provision.sh` can unpack it on a
rented machine that has only a driver.

The rendezvous server builds without cgo:

```
CGO_ENABLED=0 go install github.com/kafila-research/protocol/cmd/rendezvous@v0.7.2
```

`harness/rendezvous-deploy.sh` installs it on a Linux host as a service.

## Running the experiments

Every sweep is one script that reaches each member over ssh. A cell is one
model, one fleet and one division, and each session of a cell writes
`<model>_k<members>_<division>_s<n>.json` with a trace beside it. After the
last session, the sweep merges the cell into `<model>_k<members>_<division>.json`.
A session already on disk is skipped, so an interrupted sweep resumes when you
start it again.

**Kafila.** `harness/planner-sweep.sh` takes the fleet in `FLEET_SPEC` and the
rendezvous in `RV`. `ALLOCS` lists the divisions to compare:

| Division | Meaning |
|---|---|
| `planner` | the full planner |
| `all` | the planner with every member kept |
| `pinned` | the planner with the head held where the session opened |
| `counted` | the planner with the ring ordered by the number of relayed edges |
| `memory` | blocks in proportion to memory |
| `even` | equal blocks per member |
| `bandwidth` | blocks in proportion to memory bandwidth |
| `single` | the whole model on one member |

**Petals and exo.** `harness/petals-sweep.sh` and `harness/exo-sweep.sh` run
them on the same machines and record the same fields. `harness/petals-provision.sh`
and `harness/exo-provision.sh` install each one at the commit the paper used.
Both reach their peers through a Tailscale network, because neither can connect
machines behind different NATs on its own.

**The Global fleet.** Copy `harness/global/fleet.env.example` to
`harness/global/fleet.env`, fill it in, and run `run-kafila.sh`,
`run-kafila-nodraft.sh`, `run-petals.sh` and `run-exo.sh`. To run the systems in
turn, one session at a time, use
`SESSIONS=5 harness/rounds.sh run-kafila.sh run-petals.sh run-exo.sh`.

**The Qwen3 fleets.** Each folder in `data/qwen3/` has a `provenance.json` that
lists the fleet, the settings and the commits that produced it. Set
`FLEET_SPEC`, `MODELS` and `ALLOCS` from it to repeat a run.

## Settings

| | Qwen3 fleets | Global fleet |
|---|---|---|
| Kafila commit | `fb40395` | `3fc792c` |
| Model | Qwen3-8b, 14b and 32b, bf16 | Llama-3.3-70B-Instruct, bf16 for Kafila, fp16 for Petals and exo |
| Answer | 64 tokens, greedy, seed 7 | 64 tokens, greedy, seed 7 |
| Sessions per cell | 5 | 5 with speculative decoding, 1 without |
| Context | 16384 (LAN and 32b cells) or the model's default | 4096 |
| Load tests | 1 and 4 clients | 1 and 4 clients, each capped at 600 s |
| Speculative decoding | off | on, drafter chosen by audition |
| Petals | | 2.3.0.dev2, commit `22afba6`, private swarm |
| exo | | ex-exo, commit `e4238f9` |

A run that reaches the 600 s cap is measured over the tokens it produced.

## What changed to run Petals and exo

Neither system changed in how it divides the model, computes a token or
schedules requests. The changes concern start-up and connection only.

- Each Petals server joins with every running server as an initial peer, a
  documented option, because one server's 576 ms path to the first server made
  its join time out (`harness/petals-sweep.sh`).
- Each Petals server downloads only the tensors of the blocks it serves, by
  byte range (`harness/petals_block_fetch.py`, applied by
  `harness/petals-provision.sh`), where Petals would otherwise download whole
  checkpoint files.
- Each exo node fetches only the tensors of its own layers
  (`harness/exo_shards.py`), loads them once (exo started two concurrent loads
  and ran the A6000 out of memory), and waits 60 s before declaring a peer dead
  (`harness/exo_timed.py`).
- The tinygrad version exo pins gets two fixes (`harness/exo-provision.sh`).
  It picks the PTX version by architecture number, so that RTX 50-series cards
  accept its kernels, and it renders fp16 constants beyond the fp16 range as
  infinity.
- exo cannot cancel a request, so a request abandoned at the 600 s cap stays in
  the ring. Each session therefore starts from fresh exo processes.

## Notes on the runs

- **Two Kafila versions.** The Qwen3 fleets ran in September 2026 on
  `fb40395`, which keeps every member, orders the ring by the earlier rule
  described in the paper and has no speculative decoding. The Global fleet ran
  in November and December 2026 on `3fc792c`, which adds member selection,
  ordering by measured edge cost, speculative decoding and encrypted relay
  streams.
- **NAT emulation.** Table 3 comes from the tests in `nat-emulation/` built
  against `kafila-qwen3/`. There, the ordinary and restrictive pairs punch a
  direct path although the reachability rule predicts a relay. In `3fc792c` a
  punched path counts as direct only once a QUIC connection runs over it, and
  those two pairs then fall back to the relay.
- **Fleet changes on the Global fleet.** The EU West RTX 3090 failed before
  Petals session 2 and was replaced by another EU West RTX 3090. The six rented
  machines reached the provider's 24-hour limit after the Petals sessions, so
  exo sessions 2 to 5 ran on new machines of the same models in the same
  regions, except the RTX A6000, which moved from US West to US Central. Kafila
  and session 1 of Petals and exo ran on the original machines.
- **exo session 1** ran no load tests, so exo's figures in Table 5 cover
  sessions 2 to 5.
- **`pinned` session 5.** The head crashed 17 s into the four-client test,
  inside MLX during speculative decoding. Its four-client figure records the
  crash and was kept as recorded. The log is in
  `data/global/kafila/logs/llama-3.3-70b_k7_pinned_s5/a6000.log`.
- **Machine names and paths.** Home directories and the build host's name are
  replaced with placeholders in the logs. The rented machines no longer exist.

## Data format

Each session's JSON holds the plan (`stages`, with each member's blocks and
measured compute), the ring order and every edge (`ordering`, `edges`), the
measured runs (`runs`), the load tests (`loads`), the warm-up, and the
per-token circuit breakdown (`circuit`). The `.trace.ndjson` beside it has one
line per frame. `logs/` holds each machine's log for that session, `hosts/`
describes each machine, and `provenance.json` records the commits, fleet and
settings of the sweep.

## Licence

Kafila is available under the PolyForm Noncommercial License 1.0.0 or a
commercial licence; see [LICENSE.md](LICENSE.md). The same terms cover the
harness, analysis scripts and data in this repository. Ollama's MIT licence and
other third-party notices are kept in each snapshot.
