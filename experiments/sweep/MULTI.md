# Multi-step skips (written after the single-step sweep, before any multi-step run)

Same setups, seed, resolution and metrics as PREREG.md. Prompts: the first 40 of
prompts_stage2.json (flux28: first 20). The 150 held-out prompts stay unused.

Skip sets (0-based steps):
| setups | two | spread3 | run3 | half |
| 8-step | 3,5 | 3,5,7 | 4,5,6 | - |
| ideogram (12) | 5,8 | 4,7,10 | 6,7,8 | - |
| flux28 (28) | 10,18 | 8,14,20 | 13,14,15 | 4,6,...,26 (12 steps) |

Arms per set: cache (skip with cached residual), drop (same steps removed from
the schedule, same number of model calls), and fewer: a normal run with
num_inference_steps = N - k (same number of calls, the pipeline's own schedule).
All compared to the N-step uncached reference.

Test per setup and set: mean LPIPS(cache) minus the better of mean LPIPS(drop)
and mean LPIPS(fewer), paired bootstrap 95% CI. "Cache helps" only if the CI is
below 0 against BOTH drop and fewer. PSNR and SSIM are reported too. All setups
and sets are reported.
