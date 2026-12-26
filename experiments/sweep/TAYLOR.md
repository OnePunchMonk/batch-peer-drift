# TaylorSeer calibrator (written after the multi-step runs, before any TaylorSeer run)

Same setups, prompts, seed, skip sets and weights as MULTI.md. New arms: cached
skip with cache-dit's TaylorSeerCalibratorConfig, taylorseer_order 1 (the
default), F1B0, warmup 2, same static mask:
- o1: stock cache-dit 1.5.11. A code review before the run found that stock
  forms its first derivative only from step 3, so a skip at step 3 equals plain
  reuse.
- o1fix: the same with one condition in TaylorSeerState.derivative changed from
  `current_step > 1` to `window > 0`, so the derivative starts at step 1. A
  modified library, reported as such.
Order 2 is not run (in stock it duplicates order 1 on half of the 8-step sets). Drop and plain-cache costs are reused from
the multi run; the regenerated reference must match its saved reference
(LPIPS <= 0.001), else the setup is invalid.

Test per setup, set and order: mean LPIPS(TaylorSeer) minus mean LPIPS(drop),
paired bootstrap 95% CI. "helps" if CI below 0, "worse" if above, else no clear
difference. Also reported against plain cache. Both arms are reported; no picking
the better one per setup.
