# Test 7: do the results depend on our prompt set? (written before any run)

Prompts: 100 drawn from PartiPrompts (google-research/parti, Apache-2.0) with
random.Random(20261226).sample, excluding exact matches of earlier prompts.
No prompt is edited or dropped. Seed 0 only, so 100 samples.

Setups: turbo8 (FLUX.1-dev + Turbo, step 4) and zimage (Z-Image Turbo, step 4),
1024px, H100, arms and costs as in alloc/PREREG.md and models/PREREG.md.

Fixed k = 50 for both, ranked by score:
low = skip the 50 lowest, high = skip the 50 highest, random = 50 * mean(cost) / 100.
PASS iff high <= 0.85 * low AND high <= 0.95 * random.
Also report the prompt bootstrap 95% CI of high - low and Spearman(score, cost).

Turbo only, fixed cut-off (chosen on test 1 data): flipped skips iff score > 0.118652,
ordinary iff score < 0.12. Same pass rule as test 5 in cutoff/PREREG.md.

Invalid run: as in the two earlier PREREGs.

## Second round (added 26 Dec, after the turbo8 and zimage results, before any run)

Two more models, same 100 prompts, seed 0, k = 50, same pass rule, step 4 of 8,
1024px, H100:
- ernie: baidu/ERNIE-Image-Turbo, guidance_scale 1.0, prompt enhancer off.
- qwen: Qwen/Qwen-Image-2512 + lightx2v 8-step V1.0 bf16 LoRA, true_cfg_scale 1.0,
  the Lightning scheduler (shift 3).
No cut-off test. Both verdicts are reported whatever they are.
