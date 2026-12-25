# Does a shared cache skip decision hurt batched diffusion requests?

**Result: no quality penalty detected on FLUX.1-dev, but outputs depend on who you are batched with.** The per-request fix was not built.

When requests are batched, cache-dit averages the feature change over the whole batch and makes one skip or compute decision for everyone. This tests whether that hurts quality, before building a per-request fix.

![Experiment](experiment.png)

## Setup

| Item | Value |
|---|---|
| Model | black-forest-labs/FLUX.1-dev at `45d95c49` |
| Hardware | 1x H100 80GB HBM3 (Modal) |
| Stack | torch 2.7.1, diffusers 0.36.0, transformers 4.57.6, cache-dit 1.5.1 |
| Images | 1024px, 28 steps, guidance 3.5, bfloat16 |
| Cache | DBCache F1B0, threshold 0.12, warmup 8 |
| Samples | 16 prompts x 2 seeds, batch 4, 3 random peer compositions |

## Results

![Results](results.png)

| Measure | Result | Stop rule |
|---|---|---|
| Added harm vs uncached, median (LPIPS) | 0.000 | < 0.01 |
| Skipped steps that differ from solo, eligible steps | **11.56%** (222 of 1920) | < 5%, **exceeded** |
| Fixed schedule minus adaptive, median LPIPS (vs solo / vs batched) | -0.007 / -0.009 | <= 0.01 at no more compute |
| Replay check, max LPIPS | 0.000 | <= 0.005 |
| Samples whose schedule depends on batch peers | 17 of 32 | |
| Batched-schedule image vs solo image, changed runs (median / max) | 0.006 / 0.059 | |
| Same, worst 256px tile (median / max) | 0.015 / 0.120 | |

The first stop rule needs both lines to hold, so it did not fire. The second (a fixed schedule is as good) did at 0.12, but not at threshold 0.2.

**Which disagreement number to use.** The in-batch shadow rate (3.75% at threshold 0.12) compares each request with the batch decision on the batch's own trajectory and understates the effect. The numbers above compare actual schedules against solo runs.

![Drift](drift.jpg)

| Arm | LPIPS to uncached (mean) | Seconds per image |
|---|---|---|
| Uncached, batch 1 | reference | 6.58 |
| Uncached, batch 4 | 0.028 | 6.34 |
| Cached, batch 1 | 0.090 | 3.95 |
| Cached, batch 4 | 0.094 | 3.74 |
| Batched schedule replayed at batch 1 | 0.087 | 3.89 |

- Batching changed which steps were skipped in 53 of 96 runs, but the computed step count matched in 90 of 96.
- Replaying those schedules at batch 1 was no further from the uncached image than solo caching. The images still differ from the solo ones: this is a reproducibility effect more than a quality one.
- Batching alone gained little throughput here (6.58 to 6.34 s per image).

![Samples](samples.jpg)

## Boundary runs

Same harness, one H100 80GB, 1024px, batch 4, 16 prompts x 2 seeds, 3 peer mixes.

![Boundary](boundary.png)

| Setting | Skipped steps differing from solo | Peer-dependent samples | Drift vs solo, median / max | Added harm, median / max | Fixed schedule minus adaptive |
|---|---|---|---|---|---|
| dev, threshold 0.12 | 11.6% | 17/32 | 0.006 / 0.059 | 0.000 / 0.001 | -0.007 |
| dev, threshold 0.12, hard peer mix | 12.2% | 21/32 | 0.006 / 0.059 | 0.000 / 0.001 | not run |
| dev, threshold 0.20 | 12.6% | 25/32 | 0.021 / 0.066 | -0.008 / 0.015 | +0.019 |
| dev, threshold 0.30 | 9.0% | 18/32 | 0.017 / 0.061 | -0.004 / 0.006 | -0.025 |
| 8-step Turbo LoRA, warmup 2 | 6.3% | 20/32 | 0.037 / 0.101 | 0.000 / 0.021 | +0.005 |

Drift is LPIPS between an image made with the batched schedule and the solo cached image, over runs whose schedule changed. Harm is the change in distance to the uncached image.

![Turbo drift](drift_turbo8.jpg)

- No setting showed a typical quality penalty. Some individual Turbo and threshold 0.2 cases were worse by more than 0.01.
- Every setting showed outputs depending on batch peers. The effect was largest with the 8-step LoRA.
- Negative harm at 0.2 is partly because batched runs computed slightly more steps.
- A fixed schedule was better than adaptive caching at some thresholds and worse at others. Do not generalise from the 0.12 result.
- The hard peer mix (one high-change request with three low-change ones) was not clearly worse than random mixes.

Reports and raw manifests per run are in [boundary/](boundary/).

## Limits

One base model, batch 4, 16 prompts, LPIPS only. Larger batches, video models and CFG models were not tested. Krea, realism and Hyper variants are implemented in the harness but were not run.

## Reproduce

```sh
modal run bench/modal_app.py -- --variant dev --smoke --analyze
modal run bench/modal_app.py -- --variant dev --analyze
```

The full run used about 2.7 USD of Modal credit, 3.3 USD including smoke tests and CPU checks; the boundary runs used about 6.2 USD more. The script defaults to an 8 hour timeout; set `BENCH_TIMEOUT` (seconds) to cap spend.

Raw data: [report.md](report.md), [report.json](report.json), [manifest.jsonl](manifest.jsonl), [run_config.json](run_config.json). The full set of 352 PNGs (610 MB) is not committed. Harness spec: [bench/SPEC.md](../../../bench/SPEC.md).
