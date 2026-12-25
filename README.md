# batch-peer-drift

**Same prompt, same seed, different batch mates: with step caching on, you can get a different image.**

![Two batched runs of one prompt and seed](docs/media/demo.png)

Step caches such as cache-dit skip transformer blocks on steps where features barely change. When requests are batched, the change is averaged over the whole batch, so one skip or compute decision covers everyone. This repo measures what that does to each request.

## Findings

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

## System design

![High level design](docs/design/hld.png)

![Low level design](docs/design/lld.png)

Editable sources are the `.excalidraw` files next to each image.

## Check your own prompts

`bench/batch_check.py` runs prompts alone, batched and batched in reverse order, then reports changed skip decisions and image differences. It has been tested on a tiny CPU pipeline, not yet on a full model.

```sh
pip install -r bench/requirements.txt
python bench/batch_check.py --pipeline black-forest-labs/FLUX.1-dev \
  --threshold 0.12 --steps 28 --max-warmup-steps 8 \
  --prompt "a cat" --prompt "a dog" --prompt "a red car" --prompt "a portrait"
```

## Reproduce

```sh
python -m unittest discover -s bench
modal run bench/modal_app.py -- --variant dev --analyze
```

Set `BENCH_TIMEOUT` (seconds) to cap GPU spend. Harness details: [bench/SPEC.md](bench/SPEC.md).

## Credits

Built on [cache-dit](https://github.com/vipshop/cache-dit) (Apache-2.0); `steps_mask_from_bins` in `bench/bench_common.py` mirrors its step-mask function for testing. Images are generated with [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) under its non-commercial license. No license has been selected for this repository yet.
