# batch-peer-drift

**What does step caching really do to a diffusion model's output?** Code, rules and results for two questions: does a shared batch change your image, and is caching a step better than dropping it?

**Read the write-up:** [avayaaggarwal.com](https://www.avayaaggarwal.com/writing/caching-vs-dropping-diffusion-steps) · [Hugging Face Space](https://huggingface.co/spaces/OnePunchMonk101010/caching-vs-dropping-diffusion-steps)

![Two batched runs of one prompt and seed](docs/media/demo.png)

*Same prompt, same seed, different batch mates: with step caching on, you can get a different image.*

## Results at a glance

| Question | Short answer |
|---|---|
| [Is caching a step better than dropping it?](#cache-or-drop) | Usually not |
| [Does TaylorSeer change that?](#taylorseer) | Only on some skips |
| [Do quality scores notice?](#quality-and-latency) | Mostly not |
| [Does a shared batch hurt?](#batch-mates) | Not typical quality; it does hurt reproducibility |
| [Should calm requests be the ones that skip?](#which-requests-should-skip) | Depends on the model |
| [Can a threshold give a guarantee?](#a-fidelity-bound) | Yes, for one setting |

In tables, **bold** marks the lowest (best) value compared. It does not mean the gap is statistically significant.

## Quickstart

Check your own prompts: `bench/batch_check.py` runs prompts alone, batched and batched in reverse order, then reports changed skip decisions and image differences. It has been tested on a tiny CPU pipeline, not yet on a full model.

```sh
pip install -r bench/requirements.txt
python bench/batch_check.py --pipeline black-forest-labs/FLUX.1-dev \
  --threshold 0.12 --steps 28 --max-warmup-steps 8 \
  --prompt "a cat" --prompt "a dog" --prompt "a red car" --prompt "a portrait"
```

Reproduce the study:

```sh
python -m unittest discover -s bench
modal run bench/modal_app.py -- --variant dev --analyze
```

Set `BENCH_TIMEOUT` (seconds) to cap GPU spend. Harness details: [bench/SPEC.md](bench/SPEC.md).

## Cache or drop

Eight setups, DrawBench prompts, 1024px, H100, cache-dit 1.5.11 with plain first-block residual reuse (F1B0). "Drop" removes the same steps from the schedule, so both make the same number of model calls. LPIPS to the uncached image, lower is better.

25 multi-step skip patterns (2, 3 or 12 skipped steps, [rules written first](experiments/sweep/MULTI.md), [numbers](experiments/sweep/results/multi_summary.txt)):

| Cache against drop | Patterns | With a gap of 0.01 or more |
|---|---|---|
| Cache better | 5 | 2 (ERNIE only) |
| No clear difference | 7 | 0 |
| Cache worse | 13 | 10 |

| Example | Cache | Drop | Normal run with fewer steps |
|---|---|---|---|
| Qwen-Image Lightning, 3 of 8 steps | 0.519 | **0.128** | 0.264 |
| Z-Image Turbo, 3 consecutive of 8 | 0.162 | **0.087** | 0.176 |
| FLUX.1-dev, 12 of 28 | 0.130 | **0.129** | 0.313 |
| ERNIE-Image-Turbo, 3 of 8 | **0.046** | 0.057 | 0.239 |

Single skips at every step give the same picture ([rules](experiments/sweep/PREREG.md), [numbers](experiments/sweep/results/single_summary.txt)).

## TaylorSeer

The TaylorSeer calibrator (order 1, same skipped steps, [rules written first](experiments/sweep/TAYLOR.md), [numbers](experiments/sweep/results/taylor_summary.txt)) helps on some skips and hurts on more:

| TaylorSeer against drop, 25 patterns | Better | No clear difference | Worse |
|---|---|---|---|
| Stock 1.5.11 | 6 (3 with a gap of 0.01 or more) | 4 | 15 (13) |
| Derivative starting one step earlier (modified library) | 3 (2) | 4 | 18 (15) |

| Example | TaylorSeer (stock) | Drop | Plain cache |
|---|---|---|---|
| ERNIE, 3 separated of 8 | **0.032** | 0.057 | 0.046 |
| FLUX.1-dev Turbo, 3 separated of 8 | **0.107** | 0.127 | 0.126 |
| FLUX.1-dev, 12 separated of 28 (20 prompts) | **0.110** | 0.129 | 0.130 |
| Krea 2 Turbo, 3 consecutive of 8 | 0.413 | **0.133** | 0.207 |

Its wins are on separated skips. On 3 consecutive skips it is worse than drop everywhere except FLUX.1-dev at 28 steps, where there is no clear difference. In stock 1.5.11 the first derivative is only formed from step 3, so an 8-step run that skips step 3 gets plain reuse.

## Quality and latency

ImageReward 1.0 and CLIP ViT-L/14 on the same images ([numbers](experiments/sweep/results/scores_summary.txt)). Better or worse means the 95% interval of the gap to drop excludes zero.

| Against drop, 25 patterns | Better | No clear difference | Worse |
|---|---|---|---|
| Cache, ImageReward | 2 | 19 | 4 |
| TaylorSeer, ImageReward | 3 | 19 | 3 |
| Cache, CLIP | 3 | 22 | 0 |
| TaylorSeer, CLIP | 7 | 17 | 1 |

So the result above is mostly about fidelity to the uncached image, not a visible loss of quality. Cache scores worse on ImageReward for 3 consecutive skips on FLUX.1-dev Turbo and Z-Image, and for both 3-step patterns on Qwen (0.70 to 0.73 against 0.86 to 0.88). CLIP does not register the grain on Qwen and on one of those patterns scores it higher.

On an H100 80GB (3 measured prompts per arm after one warmup), cache takes 1.3% longer than drop at the median and 4.8% at most, so the two are compared at close to equal cost.

On the newer prompts, the first-block change ranked steps backwards at every step only on FLUX.1-dev Turbo and Hyper; it did not replicate on Z-Image. On FLUX, caching a step and dropping it rank prompts almost identically, so the score there tracks how sensitive a prompt is to losing a step, not a cache-specific error.

## Batch mates

Step caches such as cache-dit skip transformer blocks on steps where features barely change. When requests are batched, the change is averaged over the whole batch, so one decision covers everyone.

FLUX.1-dev on one H100 80GB, 1024px, batch 4, 16 prompts x 2 seeds, 3 peer mixes.

| Setting | Samples whose schedule depends on peers | Drift vs solo, median / max | Added harm, median / max |
|---|---|---|---|
| threshold 0.12 | 17/32 | 0.006 / 0.059 | 0.000 / 0.001 |
| threshold 0.12, hard peer mix | 21/32 | 0.006 / 0.059 | 0.000 / 0.001 |
| threshold 0.20 | 25/32 | 0.021 / 0.066 | -0.008 / 0.015 |
| threshold 0.30 | 18/32 | 0.017 / 0.061 | -0.004 / 0.006 |
| 8-step Turbo LoRA | 20/32 | 0.037 / 0.101 | 0.000 / 0.021 |

Drift is LPIPS between an image made with the batched schedule and the solo cached one, over runs whose schedule changed. Harm is the change in distance to the uncached image.

- **No typical quality loss.** Some individual cases were worse.
- **Outputs are not reproducible across batches.** If you need the same image for the same seed, run cached requests at batch size 1.
- **Scope:** one base model, one batch size, LPIPS only.

Full write-up: [study](docs/results/flux-batch-decision/README.md).

## Which requests should skip?

*These rankings compare skip rules with each other. They do not show that caching beats dropping the step.*

![Quality loss by skip rule](docs/media/results.png)

At step 4 of an 8-step run, cache-dit skips the requests whose first block changed least (relative diff below 0.12). On the distilled LoRAs tested, those were the requests that lost the most from skipping. Skipping the ones **above** a cut-off instead did better. Rules and pass criteria were written before each run.

Loss is LPIPS to the uncached image added by skipping step 4, averaged over all 64 samples (FLUX.1-dev, 1024px, batch 1, H100).

| Test | Skips | cache-dit gate | Random | Flipped gate |
|---|---|---|---|---|
| Turbo 8-step, equal skip count | 35 | 0.038 | 0.028 | **0.017** |
| Hyper 8-step, equal skip count | 54 | 0.067 | 0.060 | **0.053** |
| Turbo 8-step, fixed cut-off on new prompts | 34 vs 37 | 0.037 | 0.029 at 37 | **0.020** |

- The gap is large on Turbo and smaller on Hyper (about 20% lower loss).
- The fixed cut-off (`diff > 0.1187`) was chosen on the first Turbo run only.
- Tested for one middle step per model. This is not a general rule about cache gates.

The same ranking test on three other models (8-step Z-Image Turbo and Krea 2 Turbo at step 4, 12-step Ideogram 4.6 at step 6), skipping 32 of 64:

| Model | Lowest change | Random | Flipped | Result |
|---|---|---|---|---|
| Z-Image Turbo | 0.026 | 0.020 | **0.014** | passes, 95% CI of the gap excludes zero |
| Ideogram 4.6 | 0.0059 | 0.0049 | **0.0039** | passes, weak: 95% CI of the gap includes zero and the losses are tiny |
| Krea 2 Turbo | **0.021** | 0.022 | 0.023 | **fails**: change does not predict loss (Spearman 0.11) |

All Ideogram scores were below 0.12 and all Z-Image scores were above it, so the default threshold treats every request alike at that step. These are ranking results; using the flipped rule on either would need its own cut-off.

**Prompt set caveat.** All five setups used the same 32 LLM-written English prompts with 2 seeds, so they are not independent evidence, and the effective sample is closer to 32 than 64 because the score depends mostly on the prompt. Only the Turbo result was repeated on new prompts.

**Check on public prompts.** 100 prompts drawn at random from PartiPrompts, 1 seed, skipping 50 of 100, H100 ([pre-registration](experiments/prompts100/PREREG.md)):

| Model | Lowest change | Random | Flipped | 95% CI of flipped minus lowest |
|---|---|---|---|---|
| FLUX.1-dev Turbo | 0.030 | 0.024 | **0.018** | -0.019 to -0.008 |
| Z-Image Turbo | 0.021 | 0.016 | **0.012** | -0.012 to -0.005 |

The ranking held on both. The fixed Turbo cut-off **failed** its test: flipped skipped 51 requests against 62 for the default rule, below the required 90% (total loss 0.018 against 0.036). Set the cut-off on your own traffic. Hyper, Ideogram and Krea were not rerun.

**Two more models on the same 100 prompts: both failed.**

| Model | Lowest change | Random | Flipped | 95% CI of flipped minus lowest | Spearman |
|---|---|---|---|---|---|
| ERNIE-Image-Turbo | **0.0061** | 0.0063 | 0.0066 | -0.0005 to +0.0017 | +0.17 |
| Qwen-Image-2512 Lightning (8-step) | 0.031 | 0.028 | **0.026** | -0.012 to +0.0008 | -0.22 |

Qwen missed the pass rule narrowly (flipped was 0.86 of lowest change, the rule needs 0.85). So flipping is **not** a general property of few-step models: across seven setups it clearly helped FLUX.1-dev Turbo and Z-Image Turbo, helped Hyper and Ideogram a little or weakly, and failed on Krea 2, ERNIE and Qwen. Why it differs is not known.

Details: [alloc](experiments/alloc/PREREG.md), [replication and cut-off](experiments/cutoff/PREREG.md), [other models](experiments/models/PREREG.md).

## A fidelity bound

FLUX.1-dev, 28 steps, warmup 8, threshold 0.08, on 100 new prompts: 2 of 100 images differed from uncached by LPIPS above 0.15, at a 1.43x median speedup. That supports "fewer than 10% of requests exceed 0.15" at 95% confidence, for this setting and prompts like these. Threshold 0.12 exceeded it on 6 of 32. Details: [guarantee](experiments/guarantee/PREREG.md).

## Limits

- One seed.
- LPIPS measures closeness to the uncached image, not image quality. A run with fewer steps changes the whole image.
- TaylorSeer order 2 and other calibrators were not tested.
- A confirmation run on 150 held out DrawBench prompts was stopped early for cost and has not been analysed.
- The batch study uses one base model and one batch size.

## Repository layout

| Path | What is in it |
|---|---|
| `bench/` | Batch harness, `batch_check.py` and tests |
| `experiments/sweep/` | Cache vs drop, TaylorSeer and quality scores |
| `experiments/alloc/`, `cutoff/`, `models/`, `prompts100/` | Skip-rule tests |
| `experiments/guarantee/` | Fidelity bound |
| `docs/` | Batch study write-up, figures and design diagrams |

## System design

![High level design](docs/design/hld.png)

![Low level design](docs/design/lld.png)

Editable sources are the `.excalidraw` files next to each image.

## Credits

Built on [cache-dit](https://github.com/vipshop/cache-dit) (Apache-2.0); `steps_mask_from_bins` in `bench/bench_common.py` mirrors its step-mask function for testing. Images are generated with [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) under its non-commercial license. The 8-step LoRAs are [FLUX.1-Turbo-Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha) and [Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD). [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) and [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) have their own restrictive licenses; only metrics from them are published here. [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is Apache-2.0. PartiPrompts is Apache-2.0, as are ERNIE-Image-Turbo, Qwen-Image-2512 and the Qwen Lightning LoRA. Code is MIT licensed; see [LICENSE](LICENSE).
