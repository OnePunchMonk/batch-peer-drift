# Tests 4 and 5 (written before either run)

## Test 4: replication on Hyper-FLUX
Same as alloc/PREREG.md (same 64 prompt-seed pairs, threshold 0.12, step 4, same
PASS rule), variant hyper8 (FLUX.1-dev + Hyper-SD 8-step LoRA). k outside 8..56
means INCONCLUSIVE.

## Test 5: fixed per-request cut-off on new data (turbo8)
Cut-off set on test 1 data only: flipped gate skips step 4 iff score > 0.118652.
New 32 prompts (r01..r32) x seeds 0,1. Ordinary gate: skip iff score < 0.12.
Policy loss = sum of cost over skipped samples / 64; k = number skipped.
random_at_k = k * mean(cost) / 64.
PASS iff ALL: k_flip >= 0.9 * k_ord; loss_flip/k_flip <= 0.85 * loss_ord/k_ord;
loss_flip <= 0.95 * random_at_k_flip. Otherwise FAIL.
