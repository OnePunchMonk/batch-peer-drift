# Test 1: does cache-dit skip step 4 on the wrong images? (written before any run)

Setup: variant turbo8 (FLUX.1-dev + Turbo LoRA, 8 steps, warmup 2), threshold 0.12,
batch 1, 1024px, H100. 32 NEW prompts x seeds 0,1 = 64 samples. No prompt may
repeat bench/prompts.json.

Arms: A uncached. C cached, ordinary gate (record the step-4 residual diff and
skipped steps). S4 static mask that skips exactly step 4.

Per sample: cost = LPIPS(S4, A). Not skipping costs 0 (equals A).
Score = step-4 relative residual diff from C. Ordinary gate: skip iff score < 0.12.
k = number of samples the ordinary rule skips.
Mean loss of a policy = sum of cost over the samples it skips / 64.
- ordinary: the k lowest scores
- reversed: the k highest scores
- random: k * mean(cost) / 64 (exact expectation)

PASS only if ALL hold:
1. reversed <= 0.85 * ordinary
2. reversed <= 0.95 * random
3. 8 <= k <= 56 (otherwise the comparison is degenerate: report INCONCLUSIVE)
Otherwise FAIL. No threshold, step or metric changes after seeing results.

Also report: prompt-clustered bootstrap 95% CI of (reversed - ordinary),
Spearman correlation of score vs cost, per-sample table.

Sanity (any failure = run invalid):
- for every sample, (4 in C skipped) == (score < 0.12)
- where C skipped exactly [4]: LPIPS(C, S4) <= 0.001
- where C skipped nothing: LPIPS(C, A) <= 0.001
