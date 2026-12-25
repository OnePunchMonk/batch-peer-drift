# Test 6: does the flipped rule hold on Krea 2 and Ideogram 4.6? (written before any run)

| name | model | steps | step tested | blocks |
|---|---|---|---|---|
| krea2 | krea/Krea-2-Turbo | 8 | 4 (0-based) | transformer.transformer_blocks |
| zimage | Tongyi-MAI/Z-Image-Turbo | 8 | 4 (0-based) | transformer.layers |
| ideogram | ideogram-ai/Ideogram-4.6-dev | 12 | 6 (0-based) | transformer.layers |

1024px, batch 1, H100, warmup 2, F1B0, guidance: Krea Turbo 0.0 (passed; its pipeline
default 4.5 would run CFG), Ideogram pipeline default. Amended before any run.
Prompts experiments/alloc/prompts.json x seeds 0,1 = 64 samples. Plain text prompts.

Arms: A uncached. C cache enabled with residual_diff_threshold 1e-12 (never skips),
records the relative residual diff at the tested step = score. S static mask that
skips exactly the tested step.

cost = LPIPS(S, A). Fixed k = 32 (no dependence on any threshold).
- low:  skip the 32 lowest scores (what a "diff < threshold" gate does)
- high: skip the 32 highest scores (flipped)
- random: 32 * mean(cost) / 64
Loss = sum of cost over skipped / 64.

PASS (flipped rule holds) iff high <= 0.85 * low AND high <= 0.95 * random.
Also report: Spearman(score, cost), prompt-clustered bootstrap CI of high - low,
and how many scores fall below 0.12.

Invalid run if: any C image differs from A by LPIPS > 0.001; any S call did not skip
exactly the tested step; any score missing.
Licences are restrictive: publish metrics only, no images.

zimage row added 26 Dec, after the krea2 and ideogram results and before any zimage
run, with the same pass rule and guidance 0.0.
