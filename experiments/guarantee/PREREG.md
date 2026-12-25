# Test 2: a cache setting with a fidelity guarantee (written before any run)

Claim to test: fewer than 10% of requests differ from uncached by LPIPS > 0.15,
at 95% confidence, on FLUX.1-dev 1024px 28 steps warmup 8, batch 1, H100.

Calibration (old 32 samples): thresholds 0.08 and 0.10. Choose the largest with
at most 1 of 32 above 0.15 AND median speedup >= 1.35x. If neither: FAIL, stop.

Test: 100 fresh prompts, seed 0, the chosen threshold only.
PASS iff at most 4 of 100 exceed 0.15 (binomial test of p >= 0.10 at 0.05)
AND median uncached time / median cached time >= 1.35.

Already known: threshold 0.12 has 6/32 above 0.15, so it was not considered.
