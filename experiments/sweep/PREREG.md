# Sweep: does first-block change rank skip cost, at every step? (written before any run)

Prompts: DrawBench (sayakpaul/drawbench), 200 prompts shuffled with
random.Random(20261227): first 50 for this stage, 150 held out for confirmation.
No prompt edited or dropped. Seed 0. 1024px, H100. cache-dit 1.5.11, F1B0, warmup 2.

Setups (8): FLUX.1-dev Turbo, FLUX.1-dev Hyper, Z-Image Turbo, Ideogram 4.6,
Krea 2 Turbo, ERNIE-Image-Turbo, Qwen-Image-2512 Lightning (first 50 prompts),
FLUX.1-dev 28-step undistilled (first 20 prompts).
Positions p: every step from 2 to the last; for FLUX 28-step only
4, 8, 12, 14, 18, 22, 26.

Per sample: A uncached reference; C cache on, never skips (LPIPS(C,A) <= 0.001
else the setup is invalid); S_p cached skip at p only; D_p step p removed from
the schedule (one model call fewer, no cache). Cost = LPIPS(alex) to A, with
PSNR and SSIM also recorded.

Score (primary): relative L1 change of block 0's residual at step p against step
p-1, float32, all tokens of the scored stream, from run A.

Primary tests, per setup and position:
1. Spearman(score_p, cost of S_p) with prompt bootstrap 95% CI.
2. Ranking gain 1 - high/low with k = n//2 (low: skip lowest scores; high: skip
   highest).
Inversion at (setup, p): rho < 0 with CI below 0. Positive (cache assumption
holds): CI above 0. Otherwise inconclusive. All are reported.
3. Drop versus reuse: mean cost D_p against mean cost S_p, paired CI.
   If D_p is not worse than S_p at any position of a setup, caching does not
   help that setup at single-step level.
Gate for stage 3: continue only if inversion appears at some position other than
the step tested earlier (step 4, or 6 for Ideogram) in at least two setups, and
S_p beats D_p somewhere.

Exploratory (hypotheses only, to be confirmed on the held-out prompts): score at
p-1; blocks 1, 3, 7; image, text and padding tokens separately; numerator and
denominator; the block-0 modulated attention input (raw TeaCache-style signal).
