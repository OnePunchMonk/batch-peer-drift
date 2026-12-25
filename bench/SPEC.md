# Stage 1: does a shared cache skip decision hurt batched requests?

Cache-DiT (pinned 1.5.1, source in .ref/cache_dit for reading) decides skip/compute once for a whole batch
(CachedContextManager.similarity reduces the full tensor). Measure the harm before building anything.
No compaction code in this stage: a B=1 cached run already IS the independent per-request decision.

## Arms (same prompt, seed, initial latents across all arms; latents generated per sample on CPU from its
## latent seed = seed*1000 + prompt index, then packed with pipe._pack_latents -- diffusers 0.36
## FluxPipeline does NOT pack user latents; the batch must be [B,(h/2)*(w/2),64], shape asserted)
A uncached B=1 (reference)
B uncached B=4 (control: batching numerical drift), composition 0 grouping
C cached B=1 (independent decision)
D cached B=4 (shared decision), 3 different peer compositions from seeded permutations of the prompts
  (permuted within each seed; no batch may contain the same prompt twice), with shadow logging
E static schedule B=4 (cache-dit steps mask), computed-step count matched to the mean of C,
  composition 0 grouping
F replay B=1 (PRIMARY harm arm): for every D sample and composition, a static cache-dit steps mask
  equal to that sample's D skipped steps (computed = not skipped), policy static
R replay check B=1: for each C sample, replay C's own schedule the same way; analyze.py reports
  max LPIPS(R,C) and FAILs (exit 1) if > 0.005 (replay not faithful)

Static-mask replay was verified against .ref/cache_dit 1.5.1: can_cache checks warmup first, then the
mask (mask-1 computes, mask-0 with policy "static" caches without calling similarity()); buffers update
only on computed steps in both modes; CachedContext.warmup_steps truncates max_warmup_steps to the
mask's leading run of 1s, so a mask built from a dynamic run's actual skipped steps reproduces that
run's every decision exactly, including skipping the final step. No extra flag is needed beyond
steps_computation_policy="static" and num_inference_steps. Masks must start with 1 (step 0 always
computes dynamically) and have length == num_steps; every mask-driven call asserts actual skipped
steps == mask zeros.

## Models (--variant)
dev: black-forest-labs/FLUX.1-dev, 28 steps, guidance 3.5
krea: black-forest-labs/FLUX.1-Krea-dev, 28 steps, guidance 4.5
realism: dev + LoRA XLabs-AI/flux-RealismLora (lora.safetensors), 28 steps
turbo8: dev + LoRA alimama-creative/FLUX.1-Turbo-Alpha (diffusion_pytorch_model.safetensors), 8 steps, guidance 3.5
hyper8: dev + LoRA ByteDance/Hyper-SD (Hyper-FLUX.1-dev-8steps-lora.safetensors), 8 steps, scale 0.125, guidance 3.5
bfloat16, 1024x1024, pinned HF revisions (resolve at start and record). diffusers FluxPipeline.
LoRA loading passes revision and the explicit weight_name (no fallback chain), always applies the
scale, and asserts the adapter is active. The scale assert compares each layer's peft `scaling`
against requested_scale * alpha / r (peft 0.17.1 LoraLayer.set_scale semantics), not the raw
requested scale.

## Requirements
- Deps (modal image): torch==2.7.1, diffusers==0.36.0, transformers>=4.55.2,<5, cache-dit==1.5.1,
  peft, lpips; transitive deps constrained not over-pinned (protobuf<6).
- DBCache config: Fn=1, Bn=0, residual_diff_threshold 0.12 (flag), warmup steps: flag > variant
  default (2 for 8-step variants) > library default (8). Fail BEFORE model load if warmup >= steps.
- Cache state must be fully reset between calls (disable+enable; cache-dit issue 1482: stale markers
  across batch sizes). Assert computed+cached == num steps every call.
- Shadow logging in D: wrap similarity() to also record, per sample row, diff_i and (diff_i < threshold)
  next to the batch decision. Must not change what the library returns. Record only eligible decisions
  (those where similarity() is actually called). Zero-denominator rows record diff=None, below=False
  (the library's diff < threshold is False for non-finite diffs). Also record the per-call step list
  of skipped steps in C and D. Shadow uninstall in try/finally; torch.cuda.synchronize() around timing.
- 16 fixed, diverse prompts in bench/prompts.json (static scene, text rendering, faces, many objects,
  fine texture, flat illustration, ...) x seeds 0,1 = 32 samples.
- Save PNGs, a JSONL manifest (arm, variant, composition, sample id, seed, latent seed, steps computed,
  skipped steps, wall time, versions, revisions, GPU name, peak VRAM), resumable per batch.
  run_config.json records all args, resolved revisions, prompts hash, versions, GPU; a resume aborts
  on any mismatch ("arms" is exempt: it only selects which arms to run). A non-empty manifest.jsonl
  without run_config.json also aborts (the results' configuration would be unknown). Manifest
  loading drops only an incomplete final record with no trailing newline (a crash mid-write); a
  newline-terminated malformed record raises. Batches are atomic: re-run
  the whole batch if any row/PNG is missing, dropping stale rows first (no duplicate rows).
  Time only after one warmup call per arm.
- bench/analyze.py (pure, numpy/torch/lpips): requires the exact full matrix (every arm A-R, every
  sample, all compositions for D and F) else errors; derived (E/F/R) rows are verified against the
  current source rows -- recorded source schedule and mask must match, actual skipped_steps must
  equal the zeros of the mask/source schedule, and steps_computed must equal
  num_steps - len(skipped_steps); no inf/NaN in JSON output (PSNR capped at 100,
  LPIPS checked finite, allow_nan=False). Paired LPIPS(alex)+PSNR against A.
  PRIMARY harm_i = mean over compositions of [LPIPS(F_i,A_i) - LPIPS(C_i,A_i)] (all B=1).
  Secondary: excess_i = [LPIPS(D_i,A_i) - LPIPS(C_i,A_i)] - [LPIPS(B_i,A_i) - 0] (D averaged over
  compositions) and raw LPIPS(D,A), LPIPS(B,A), LPIPS(D,B), LPIPS(C,A), LPIPS(F,A).
  Bootstrap 95% CI clustered by prompt; p90/max harm; per-composition values. Disagreement rate.
  E vs C: median SIGNED LPIPS(E,A)-LPIPS(C,A) and mean computed steps of E and D.
- Predeclared gates, printed by analyze.py:
  STOP if median harm < 0.01 AND disagreement < 5%.
  STOP if median(LPIPS(E,A) - LPIPS(C,A)) <= 0.01 (signed) AND E computes no more steps than D on
  average (signed comparison; no wall-time gate).
- --smoke flag: 2 prompts, 1 seed, 4 steps-safe config, 512px.
- bench/modal_app.py: one GPU function (gpu from --gpu, default "H100!"), HF secret, a volume for
  weights and results, hard timeout, deps pinned as above. .env() before add_local_*; the local
  entrypoint takes *args and forwards CLI flags; the volume is committed in try/finally and after
  every arm (one subprocess per arm) so a timeout keeps results.
- bench/test_bench.py: CPU tests with a tiny fake transformer/tensors for the shadow wrapper
  (returns identical value to the original; per-row math correct; zero-denominator guard),
  permutation compositions (no duplicate prompt per batch), the static mask and replay masks,
  run_config compare, atomic-batch resume planning, and the analysis math.
- bench/test_integration.py: CPU unittest with real cache-dit 1.5.1 + diffusers FluxPipeline at a
  tiny random config (no downloads; prompt_embeds passed, output_type="latent"). Runs uncached,
  cached B=1, cached B=4 with shadow, and replay via run_bench.py's real factored functions; asserts
  the shadow batch decision equals the actual skipped steps, replay of a B=1 schedule reproduces the
  B=1 cached output exactly, and packed latents are accepted.

Check every cache-dit API against .ref/cache_dit source; do not guess signatures. Do not edit outside bench/.
