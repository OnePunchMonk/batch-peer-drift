#!/usr/bin/env python3
"""Stage-1 bench runner (GPU): does a shared cache skip decision hurt batched requests?

Arms (same prompt, seed and initial latents across all arms; latents are
generated per sample on CPU from the sample's latent seed and PACKED with
pipe._pack_latents, because diffusers 0.36 FluxPipeline does not pack user
latents -- SPEC.md):
  A  uncached B=1 (reference)
  B  uncached B=4 (control: batching numerical drift), composition 0 grouping
  C  cached   B=1 (independent per-request decision)
  D  cached   B=4 (shared batch decision), 3 seeded peer compositions,
     with shadow logging of per-row diffs next to the batch decision
  E  static schedule B=4 (cache-dit steps mask), computed-step count matched
     to the mean of C, composition 0 grouping
  F  replay B=1: for every D sample and composition, a static steps mask
     equal to that sample's D skipped steps (PRIMARY harm arm, SPEC.md)
  R  replay check B=1: for each C sample, replay C's own schedule the same
     way; analyze.py FAILs if max LPIPS(R,C) > 0.005 (replay not faithful)

Outputs (under --out, default bench/results/<variant>):
  png/            one PNG per sample per arm per composition
  manifest.jsonl  one JSON line per sample per arm per composition
  run_config.json full configuration; a resume aborts on any mismatch
                  (SPEC.md; "arms" is exempt: it only selects work), and
                  a non-empty manifest.jsonl without run_config.json aborts
                  too (the results' configuration would be unknown)

Derived rows record their source schedule so a resume can detect staleness
: F rows record their source D skipped_steps
(source_skipped_steps), R rows their C schedule, E rows the mask
(steps_mask). On resume a derived row whose source differs from the current
source rows is stale and regenerated; analyze.py verifies the F/R/E
schedules against the current D/C rows and errors on mismatch.

Resume is batch-atomic: a batch is re-run in full when any of
its rows or PNGs is missing, and its stale rows are dropped first, so no
duplicate rows can survive. Manifest rewrites are atomic (temp file +
os.replace) and loading tolerates only a truncated final line (SPEC.md
#4). run_config.json also records reset_every_call; the
runner checks run_config and the pending batches BEFORE from_pretrained and
exits without loading the model when nothing is pending.

VAE decoding uses pipe.vae.enable_slicing() so 1024px B=4
batches fit; this bench needs an 80GB-class GPU (e.g. H100 80GB, the modal
default "H100!").

cache-dit APIs used here were checked against .ref/cache_dit (cache-dit 1.5.1):
  - cache_dit.enable_cache(pipe, cache_config=DBCacheConfig(...))
      caching/cache_interface.py
  - DBCacheConfig fields Fn_compute_blocks / Bn_compute_blocks /
    residual_diff_threshold / max_warmup_steps / num_inference_steps /
    steps_computation_mask / steps_computation_policy
      caching/cache_contexts/cache_config.py
  - cache_dit.disable_cache(pipe) + enable_cache(...) as a full state reset
    between calls (cache-dit issue 1482: stale markers across batch sizes).
    The FLUX patch functor is idempotent (guarded by transformer._is_patched,
    caching/patch_functors/functor_base.py) and disable restores the original
    __call__/forward (caching/cache_adapters/cache_adapter.py).
  - CachedContextManager.similarity(t1, t2, *, threshold, parallelized, prefix)
    wrapped by shadow.SimilarityShadow for arm D
      caching/cache_contexts/cache_manager.py
  - per-call skipped steps via pipe._context_manager -> context.get_cached_steps()
    / context.executed_steps; asserted computed + cached == num_steps every call

Static-mask replay verification (SPEC.md, checked against .ref/cache_dit):
  - CachedBlocks_Pattern_Base.forward (caching/cache_blocks/pattern_base.py)
    always runs the Fn blocks, then asks context_manager.can_cache(); buffers
    are only updated on computed steps, in both dynamic and static mode.
  - can_cache (caching/cache_contexts/cache_manager.py) checks warmup FIRST,
    then the steps mask: mask-1 steps compute (is_in_full_compute_steps),
    mask-0 steps with policy "static" cache immediately WITHOUT calling
    similarity(). No last-step forcing exists anywhere on this path (the
    forcing in cache_dit.steps_mask applies only to predefined policies, and
    we pass steps_computation_mask directly).
  - CachedContext.warmup_steps (caching/cache_contexts/cache_context.py)
    truncates max_warmup_steps to the mask's leading run of 1s, so a mask
    built from a dynamic run's actual skipped steps reproduces that run's
    warmup and every compute/cache decision exactly. No extra flag is needed
    beyond steps_computation_policy="static" and num_inference_steps set.
  - Consequence: a mask-driven call must skip exactly the mask's zero steps;
    run_batch asserts this for every E/F/R call. Masks must start with 1
    (step 0 always computes dynamically) and have length == num_steps.

Boundary runs:
  --compositions-mode adversarial --rank-manifest DIR   rank samples by mean
      shadow diff from an earlier manifest; each batch = 1 highest-change
      sample + lowest-change peers (deterministic, recorded in run_config)
  --reuse-from DIR   copy arm A (and B if present) rows+PNGs from an earlier
      run when model/lora revisions, versions, steps, guidance, size, seeds,
      prompts hash, GPU name, batch size and smoke match (threshold/warmup/
      composition settings may differ); provenance recorded per row

Example:
  python bench/run_bench.py --variant dev --out bench/results/dev
  python bench/run_bench.py --variant turbo8
  python bench/run_bench.py --variant dev --smoke --out /tmp/smoke
  python bench/run_bench.py --variant dev --compositions-mode adversarial \
      --rank-manifest bench/results/dev --out bench/results/dev-adv
  python bench/run_bench.py --variant dev --threshold 0.2 \
      --reuse-from bench/results/dev --out bench/results/dev-t02
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as common
from shadow import SimilarityShadow, rows_for_sample


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, choices=sorted(common.VARIANTS))
    p.add_argument("--arms", default=common.DEFAULT_ARMS,
                   help="comma-separated subset of %s (run in canonical order)"
                        % ",".join(common.ARMS))
    p.add_argument("--out", default=None,
                   help="output dir (default bench/results/<variant>[-smoke])")
    p.add_argument("--smoke", action="store_true",
                   help="2 prompts, 1 seed, 4 steps, 512px, batch 2, warmup 1")
    p.add_argument("--threshold", type=float, default=common.DEFAULT_THRESHOLD,
                   help="DBCache residual_diff_threshold (default 0.12)")
    p.add_argument("--max-warmup-steps", type=int, default=None,
                   help="DBCache max_warmup_steps; default: variant default "
                        "(2 for 8-step variants) else the library default (8). "
                        "Must be < num steps; the runner fails before model load.")
    p.add_argument("--batch-size", type=int, default=common.DEFAULT_BATCH_SIZE)
    p.add_argument("--compositions", type=int, default=common.DEFAULT_COMPOSITIONS,
                   help="number of peer compositions for arms D and F")
    p.add_argument("--compositions-mode", default="random",
                   choices=["random", "adversarial"],
                   help="peer composition mode for arms B/D/E: "
                        "'random' (seeded permutations) or 'adversarial' "
                        "(each batch = 1 highest-change sample + lowest-change "
                        "peers, ranked by mean shadow diff from "
                        "--rank-manifest; deterministic, recorded in "
                        "run_config.json)")
    p.add_argument("--rank-manifest", default=None,
                   help="earlier manifest.jsonl (or results dir containing "
                        "one) whose arm D shadow diffs rank samples for "
                        "--compositions-mode adversarial; required in that "
                        "mode, error if any sample has no usable rank")
    p.add_argument("--reuse-from", default=None, metavar="DIR",
                   help="copy arm A (and B if present) rows+PNGs from an "
                        "earlier run's results dir, ONLY when "
                        "model/lora revisions, versions, steps, guidance, "
                        "size, seeds, prompts hash, GPU name, batch size and "
                        "smoke match (threshold/warmup/composition settings "
                        "may differ); provenance is recorded on each copied "
                        "row; error otherwise")
    p.add_argument("--composition-seed", type=int, default=common.DEFAULT_COMPOSITION_SEED)
    p.add_argument("--seeds", default="0,1", help="comma-separated seeds")
    p.add_argument("--steps", type=int, default=None, help="override variant steps")
    p.add_argument("--guidance", type=float, default=None, help="override guidance scale")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--model-revision", default=None, help="pin HF revision (default: resolve at start)")
    p.add_argument("--lora-revision", default=None)
    p.add_argument("--lora-weight-name", default=None,
                   help="override the variant's explicit LoRA weight_name")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-reset-every-call", action="store_true",
                   help="only reset cache state at arm switches instead of before "
                        "every call (default: disable+enable before every call); "
                        "recorded in run_config.json")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Factored, importable core (exercised by bench/test_integration.py -- the
# test drives these real functions, not copies). Heavy imports (torch,
# diffusers, cache_dit) happen inside main() or are passed in, so this module
# imports cleanly on a CPU-only machine.
# ---------------------------------------------------------------------------

def latent_shape(pipe, height, width):
    """Unpacked per-sample latent shape (C, h, w), mirroring diffusers
    FluxPipeline.prepare_latents:
      h = 2 * (H // vae_scale_factor // 2), C = transformer.in_channels // 4"""
    vae_scale = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    h = 2 * (int(height) // vae_scale // 2)
    w = 2 * (int(width) // vae_scale // 2)
    in_ch = int(getattr(pipe.transformer.config, "in_channels", 64))
    return (in_ch // 4, h, w)


def build_packed_latents(torch, pipe, samples, height, width):
    """Per-sample initial latents for every arm.

    Each sample's noise is generated on CPU from its unique latent seed
    (seed*1000 + prompt index, SPEC.md) and PACKED with pipe._pack_latents
    (diffusers 0.36 FluxPipeline does not pack user latents; it
    expects them already packed as [B, (h/2)*(w/2), 4*C]).

    Returns (latents, packed_shape): {sample_id: FloatTensor [1, seq, 4*C]}
    on CPU, and packed_shape = (seq, 4*C).
    """
    c, h, w = latent_shape(pipe, height, width)
    packed_shape = ((h // 2) * (w // 2), c * 4)
    latents = {}
    for s in samples:
        g = torch.Generator(device="cpu")
        g.manual_seed(int(s["latent_seed"]))
        latent = torch.randn((1, c, h, w), generator=g, dtype=torch.float32)
        packed = pipe._pack_latents(
            latent, batch_size=1, num_channels_latents=c, height=h, width=w)
        assert tuple(packed.shape) == (1,) + tuple(packed_shape), (
            f"packed latent shape {tuple(packed.shape)} != "
            f"{(1,) + tuple(packed_shape)} for sample {s['sample_id']}")
        latents[s["sample_id"]] = packed
    return latents, packed_shape


def make_cache_config(cache_dit, *, threshold, warmup, steps, mask=None):
    """DBCacheConfig for the bench: Fn=1, Bn=0, threshold and warmup as given.
    Dynamic when mask is None; otherwise a static-policy steps mask (arms
    E/F/R). The mask must start with 1 and have length == steps."""
    kwargs = dict(
        Fn_compute_blocks=1,
        Bn_compute_blocks=0,
        residual_diff_threshold=float(threshold),
        max_warmup_steps=int(warmup),
        num_inference_steps=int(steps),
    )
    if mask is not None:
        mask = [int(m) for m in mask]
        if len(mask) != int(steps):
            raise ValueError(f"mask length {len(mask)} != num_steps {steps}")
        if not mask or mask[0] != 1:
            raise ValueError("mask must start with a compute step (1)")
        kwargs["steps_computation_mask"] = mask
        kwargs["steps_computation_policy"] = "static"
    return cache_dit.DBCacheConfig(**kwargs)


def disable_cache(cache_dit, pipe):
    """Full cache-state reset (cache-dit issue 1482 guard)."""
    if (getattr(pipe, "_context_manager", None) is not None
            or getattr(pipe.transformer, "_context_manager", None) is not None):
        cache_dit.disable_cache(pipe)


def enable_cache(cache_dit, pipe, config):
    cache_dit.enable_cache(pipe, cache_config=config)
    assert getattr(pipe, "_context_manager", None) is not None, \
        "enable_cache did not attach a context manager"


def read_skipped_steps(pipe, num_steps):
    """Per-call skipped steps + the computed+cached == num_steps assertion."""
    cm = getattr(pipe, "_context_manager", None)
    assert cm is not None, "no cache context manager after a cached call"
    contexts = []
    for name in (getattr(pipe.transformer, "_context_names", None) or []):
        try:
            contexts.append(cm.get_context(name))
        except Exception:
            pass
    if not contexts:
        ctx = cm.get_context()
        if ctx is not None:
            contexts.append(ctx)
    assert contexts, "no cache contexts found after a cached call"
    skipped = set()
    for ctx in contexts:
        cached = list(ctx.get_cached_steps())
        executed = int(ctx.executed_steps)
        assert executed == num_steps, (
            f"executed steps {executed} != num_inference_steps {num_steps}")
        assert len(cached) == len(set(cached)), f"duplicate cached steps {cached}"
        assert all(0 <= s < num_steps for s in cached), \
            f"cached step out of range: {cached}"
        computed = num_steps - len(cached)
        assert computed + len(cached) == num_steps
        skipped.update(cached)
    return sorted(skipped)


def call_pipeline(pipe, **kwargs):
    """One pipe(...) invocation. Centralized so the CPU integration test
    exercises the real call path."""
    return pipe(**kwargs)


def install_shadow(pipe, threshold):
    """Install the similarity shadow on the pipe's current context manager."""
    return SimilarityShadow(pipe._context_manager, threshold).install()


def load_lora(pipe, repo_id, revision, weight_name, scale, token):
    """Load a LoRA with explicit revision and weight_name (the
    real repo filenames live in bench_common.VARIANTS; no TypeError fallback
    chain), always apply the scale, and assert the adapter is active AND the
    scale took effect.

    The adapter must appear in pipe.get_active_adapters() -- there is no
    peft_config fallback: a silently inactive adapter must fail loudly. The
    scale is verified on every LoRA layer that carries the adapter: peft
    0.17.1 stores the per-adapter scaling in each layer's `scaling` dict as
    requested_scale * alpha / r (LoraLayer.set_scale multiplies the requested
    scale by the layer's alpha/r, read from the layer's `lora_alpha` dict --
    peft 0.17.1 LoraLayer has no `alpha` attribute), which set_adapters
    updates; the check compares against that per-layer value, not the raw
    requested scale."""
    kwargs = {"adapter_name": "bench", "revision": revision,
              "weight_name": weight_name}
    if token:
        kwargs["token"] = token
    pipe.load_lora_weights(repo_id, **kwargs)
    pipe.set_adapters("bench", float(scale))

    def _flatten(items):
        out = []
        for item in items or []:
            if isinstance(item, (list, tuple)):
                out.extend(_flatten(item))
            else:
                out.append(item)
        return out

    assert hasattr(pipe, "get_active_adapters"), (
        "pipe has no get_active_adapters(); cannot verify the LoRA adapter "
        "is active (no peft_config fallback)")
    active = _flatten(pipe.get_active_adapters())
    assert "bench" in active, (
        f"LoRA adapter 'bench' is not active after load_lora_weights "
        f"(active={active})")

    # The scale must have taken effect on every LoRA layer carrying the
    # adapter. peft 0.17.1 stores the per-adapter scaling in module.scaling
    # as requested_scale * alpha / r (LoraLayer.set_scale), so the expected
    # value is computed PER LAYER from its own lora_alpha and r -- not the
    # raw requested scale.
    scale = float(scale)
    found = []
    for name in ("transformer", "text_encoder", "text_encoder_2"):
        module = getattr(pipe, name, None)
        if module is None:
            continue
        for m in module.modules():
            scaling = getattr(m, "scaling", None)
            if isinstance(scaling, dict) and "bench" in scaling:
                r = getattr(m, "r", None)
                alpha = getattr(m, "lora_alpha", None)
                assert isinstance(r, dict) and "bench" in r, (
                    f"LoRA layer in {name} has a 'bench' scaling entry but no "
                    f"r['bench']; cannot verify the scale (peft 0.17.1 "
                    f"scaling = requested_scale * alpha / r)")
                assert isinstance(alpha, dict) and "bench" in alpha, (
                    f"LoRA layer in {name} has a 'bench' scaling entry but no "
                    f"lora_alpha['bench']; cannot verify the scale (peft 0.17.1 "
                    f"scaling = requested_scale * alpha / r)")
                expected = scale * float(alpha["bench"]) / float(r["bench"])
                found.append((name, float(scaling["bench"]), expected))
    assert found, (
        "no LoRA layer carries a 'bench' scaling entry after set_adapters; "
        "cannot confirm the LoRA scale took effect")
    bad = [(n, s, e) for n, s, e in found
           if not math.isclose(s, e, rel_tol=1e-6, abs_tol=1e-12)]
    assert not bad, (
        f"LoRA scale {scale} did not take effect on every layer (peft 0.17.1 "
        f"scaling = requested_scale * alpha / r): {bad}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    variant = common.VARIANTS[args.variant]
    smoke = args.smoke

    prompts = common.load_prompts(common.prompts_path())
    if smoke:
        prompts = prompts[:common.SMOKE["num_prompts"]]
    seeds = (common.SMOKE["seeds"] if smoke
             else [int(s) for s in args.seeds.split(",") if s.strip() != ""])
    samples = common.build_samples(prompts, seeds)
    sample_by_id = {s["sample_id"]: s for s in samples}
    sample_ids = [s["sample_id"] for s in samples]

    steps = args.steps or (common.SMOKE["steps"] if smoke else variant["steps"])
    guidance = args.guidance if args.guidance is not None else variant["guidance"]
    height = args.height or (common.SMOKE["height"] if smoke else common.DEFAULT_HEIGHT)
    width = args.width or (common.SMOKE["width"] if smoke else common.DEFAULT_WIDTH)
    batch_size = common.SMOKE["batch_size"] if smoke else args.batch_size

    requested_arms = {a.strip().upper() for a in args.arms.split(",") if a.strip()}
    bad = requested_arms - set(common.ARMS)
    if bad:
        raise SystemExit(f"unknown arms: {sorted(bad)}; choose from {common.ARMS}")
    arms = [a for a in common.ARMS if a in requested_arms]  # canonical order
    reset_every_call = not args.no_reset_every_call  # recorded in run_config

    out_dir = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results",
        args.variant + ("-smoke" if smoke else ""))
    png_dir = os.path.join(out_dir, "png")
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    rc_path = os.path.join(out_dir, "run_config.json")

    # A non-empty manifest.jsonl without run_config.json holds results of
    # unknown configuration: abort before writing anything or loading the
    # model, instead of resuming/overwriting them under a new config.
    rc_error = common.resume_config_error(manifest_path, rc_path)
    if rc_error:
        raise SystemExit(rc_error)

    # --- adversarial composition ranking: pure IO, fails
    # --- BEFORE any model load; ranks are recorded in run_config.json ------
    ranks = None
    rank_manifest_info = None
    if args.compositions_mode == "adversarial":
        if not args.rank_manifest:
            raise SystemExit("--compositions-mode adversarial requires "
                             "--rank-manifest <earlier manifest.jsonl or "
                             "results dir>")
        rm_path = args.rank_manifest
        if os.path.isdir(rm_path):
            rm_path = os.path.join(rm_path, "manifest.jsonl")
        if not os.path.exists(rm_path):
            raise SystemExit(f"--rank-manifest not found: {rm_path}")
        rm_lines, _ = common.load_manifest(rm_path)
        ranks = common.mean_shadow_diffs(rm_lines, variant=args.variant)
        missing_ranks = [s["sample_id"] for s in samples
                         if s["sample_id"] not in ranks]
        if missing_ranks:
            raise SystemExit(
                f"--rank-manifest {rm_path} has no usable arm-D shadow diffs "
                f"for sample(s) {missing_ranks} (variant {args.variant}); "
                "cannot rank samples for adversarial compositions")
        rank_manifest_info = {"path": os.path.abspath(rm_path),
                              "sha256": common.file_sha256(rm_path)}
        print(f"[bench] adversarial ranking from {rm_path}: "
              f"{len(ranks)} samples ranked by mean shadow diff")

    os.makedirs(png_dir, exist_ok=True)

    # --- heavy imports (import only; NO model is loaded before the run_config
    # --- check and resume planning below, SPEC.md) ----------------------
    import torch
    import diffusers
    import transformers
    import cache_dit
    from huggingface_hub import HfApi
    from diffusers import FluxPipeline

    # --- effective warmup: resolved BEFORE model load; fail fast --
    if args.max_warmup_steps is not None:
        warmup = args.max_warmup_steps
    elif smoke:
        warmup = common.SMOKE["max_warmup_steps"]
    elif variant["warmup"] is not None:
        warmup = variant["warmup"]
    else:
        # library default, read from the installed cache-dit
        warmup = cache_dit.DBCacheConfig().max_warmup_steps
    if warmup >= steps:
        raise SystemExit(
            f"max_warmup_steps={warmup} >= num_steps={steps}: DBCache would "
            f"never cache (all steps are warmup). Pass --max-warmup-steps "
            f"< {steps} (8-step variants default to warmup=2).")

    # --- revisions: reuse the stored run_config's when resuming (no network
    # --- needed); explicit flags win and any mismatch aborts below. ---------
    stored_run_config = None
    if os.path.exists(rc_path):
        with open(rc_path, "r", encoding="utf-8") as f:
            stored_run_config = json.load(f)
    stored_revisions = (stored_run_config or {}).get("revisions") or {}
    stored_model = stored_revisions.get("model") or {}
    stored_lora = stored_revisions.get("lora") or {}

    api = None

    def resolve_revision(repo):
        nonlocal api
        if api is None:
            api = HfApi(token=args.hf_token)
        return api.model_info(repo).sha

    model_revision = (args.model_revision or stored_model.get("revision")
                      or resolve_revision(variant["model"]))
    lora_cfg = variant["lora"]
    lora_revision = lora_weight_name = None
    if lora_cfg is not None:
        lora_revision = (args.lora_revision or stored_lora.get("revision")
                         or resolve_revision(lora_cfg["repo"]))
        lora_weight_name = (args.lora_weight_name
                            or stored_lora.get("weight_name")
                            or lora_cfg["weight_name"])

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "cache_dit": cache_dit.__version__,
    }
    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else args.device

    # --- run_config.json: record config, abort resume on mismatch;
    # --- reset_every_call is part of the compared config ------
    run_config = common.build_run_config(
        variant=args.variant, smoke=smoke, threshold=args.threshold,
        warmup=warmup, batch_size=batch_size, compositions=args.compositions,
        composition_seed=args.composition_seed, seeds=seeds, steps=steps,
        guidance=guidance, height=height, width=width, device=args.device,
        model_revision={"repo": variant["model"], "revision": model_revision},
        lora=({"repo": lora_cfg["repo"], "revision": lora_revision,
               "weight_name": lora_weight_name, "scale": lora_cfg["scale"]}
              if lora_cfg is not None else None),
        versions=versions, gpu_name=gpu_name,
        prompts_sha256=common.prompts_hash(common.prompts_path()),
        arms=arms, reset_every_call=reset_every_call,
        compositions_mode=args.compositions_mode,
        rank_manifest=rank_manifest_info,
        rank_diffs=ranks)
    if stored_run_config is not None:
        mismatches = common.compare_run_config(stored_run_config, run_config)
        if mismatches:
            raise SystemExit(
                "run_config.json mismatch; refusing to mix incompatible "
                "results in " + out_dir + ":\n  " + "\n  ".join(mismatches) +
                "\nUse a fresh --out directory or restore the original "
                "configuration.")
        print("[bench] run_config.json matches; resuming")
    else:
        tmp_rc = rc_path + ".tmp"
        with open(tmp_rc, "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)
        os.replace(tmp_rc, rc_path)
        print(f"[bench] wrote {rc_path}")

    # --- compositions + expected batches (pure; no model needed) --------------
    if args.compositions_mode == "adversarial":
        compositions = common.adversarial_compositions(
            samples, ranks, n_compositions=args.compositions,
            batch_size=batch_size)
    else:
        compositions = common.make_compositions(
            samples, n_compositions=args.compositions,
            batch_size=batch_size, seed=args.composition_seed)

    def expected_for_arm(arm):
        if arm in ("A", "C", "R"):
            return [{"arm": arm, "composition": None, "batch_index": i,
                     "sample_ids": [sid]} for i, sid in enumerate(sample_ids)]
        if arm in ("B", "E"):
            return [{"arm": arm, "composition": 0, "batch_index": i,
                     "sample_ids": list(b)}
                    for i, b in enumerate(compositions[0])]
        if arm == "D":
            return [{"arm": "D", "composition": ci, "batch_index": i,
                     "sample_ids": list(b)}
                    for ci, comp in enumerate(compositions)
                    for i, b in enumerate(comp)]
        # arm F: one B=1 replay per D sample per composition
        return [{"arm": "F", "composition": ci, "batch_index": i,
                 "sample_ids": [sid]}
                for ci in range(len(compositions))
                for i, sid in enumerate(sample_ids)]

    # Plan over ALL arms (not just the requested ones) so that lines of arms
    # that are not being run in this invocation are never treated as stale and
    # dropped -- per-arm invocations (modal commits per arm) must preserve
    # earlier arms' rows. Only requested arms are executed below.
    expected = [b for arm in common.ARMS for b in expected_for_arm(arm)]

    # --- resume planning BEFORE from_pretrained ----------------
    manifest_lines, dropped_tail = common.load_manifest(manifest_path)

    # --- --reuse-from: copy arm A (and B if present) rows+
    # --- PNGs from an earlier run, only when every result-affecting field
    # --- matches; provenance is recorded on each copied row ------------------
    if args.reuse_from:
        src_dir = args.reuse_from
        src_rc_path = os.path.join(src_dir, "run_config.json")
        src_manifest_path = os.path.join(src_dir, "manifest.jsonl")
        if not (os.path.exists(src_rc_path)
                and os.path.exists(src_manifest_path)):
            raise SystemExit(f"--reuse-from {src_dir} needs run_config.json "
                             f"and manifest.jsonl")
        with open(src_rc_path, "r", encoding="utf-8") as f:
            src_config = json.load(f)
        compat_errors = common.reuse_compatibility_errors(src_config, run_config)
        if compat_errors:
            raise SystemExit(
                f"refusing --reuse-from {src_dir}: the earlier run differs in "
                "result-affecting fields (only threshold/warmup/composition "
                "settings may differ):\n  " + "\n  ".join(compat_errors))
        src_lines, _ = common.load_manifest(src_manifest_path)
        rows, skipped = common.select_reuse_rows(
            src_lines, manifest_lines, args.variant, sample_ids,
            lambda rel: os.path.exists(os.path.join(src_dir, rel)))
        provenance = {"dir": os.path.abspath(src_dir),
                      "manifest_sha256": common.file_sha256(src_manifest_path)}
        copied = 0
        for row in rows:
            dst_png = os.path.join(out_dir, row["image"])
            os.makedirs(os.path.dirname(dst_png), exist_ok=True)
            if not os.path.exists(dst_png):
                shutil.copyfile(os.path.join(src_dir, row["image"]), dst_png)
            new_row = dict(row)
            new_row["reused_from"] = provenance
            manifest_lines.append(new_row)
            copied += 1
        for row, reason in skipped:
            print(f"[bench] reuse skip {row.get('arm')}/"
                  f"{row.get('sample_id')}: {reason}")
        print(f"[bench] reused {copied} arm A/B row(s) from {src_dir} "
              f"(provenance recorded on each copied row)")

    def png_exists(rel):
        return os.path.exists(os.path.join(out_dir, rel))

    plan = common.plan_batches(expected, manifest_lines, png_exists)
    base_pending_keys = {(b["arm"], b["composition"], b["batch_index"])
                         for b in plan["pending"]}
    # Derived arms (E/F/R) whose recorded source no longer matches the current
    # source rows are stale and must be regenerated.
    derived_keys = common.derived_stale_batch_keys(
        [l for l in manifest_lines if l.get("variant") == args.variant],
        expected, sample_ids, steps, warmup, base_pending_keys)
    if derived_keys:
        plan = common.plan_batches(expected, manifest_lines, png_exists,
                                   extra_pending_keys=derived_keys)
    stale_ids = {id(l) for l in plan["stale"]}
    if stale_ids:
        manifest_lines = [l for l in manifest_lines if id(l) not in stale_ids]
        print(f"[bench] dropped {len(stale_ids)} stale manifest rows from "
              f"incomplete or outdated batches")
    if dropped_tail:
        print("[bench] dropped a truncated final manifest line (crash mid-write)")
    # Atomic rewrite (temp file + os.replace, SPEC.md): also removes a
    # dropped truncated tail before the file is opened for appending.
    common.write_manifest(manifest_path, manifest_lines)
    print(f"[bench] {len(plan['complete'])} complete batches, "
          f"{len(plan['pending'])} pending")

    pending_requested = [b for b in plan["pending"] if b["arm"] in requested_arms]
    if not pending_requested:
        print(f"[bench] nothing pending for the requested arms "
              f"({','.join(arms)}); exiting WITHOUT loading the model "
              f"")
        return

    # --- pipeline -----------------------------------------------------------
    print(f"[bench] loading {variant['model']} @ {model_revision}")
    pipe = FluxPipeline.from_pretrained(
        variant["model"], revision=model_revision,
        torch_dtype=torch.bfloat16, token=args.hf_token)
    if lora_cfg is not None:
        print(f"[bench] loading LoRA {lora_cfg['repo']} @ {lora_revision} "
              f"({lora_weight_name}, scale={lora_cfg['scale']})")
        load_lora(pipe, lora_cfg["repo"], lora_revision, lora_weight_name,
                  lora_cfg["scale"], args.hf_token)
    pipe.to(args.device)
    # sliced VAE decoding so 1024px B=4 batches fit; this bench
    # needs an 80GB-class GPU (e.g. H100 80GB, the modal default "H100!").
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)

    # --- latents (packed) -----------------------------------------------------
    latents, packed_shape = build_packed_latents(torch, pipe, samples, height, width)
    print(f"[bench] packed per-sample latent shape {packed_shape} "
          f"for {height}x{width} ({len(samples)} samples)")

    manifest_f = open(manifest_path, "a", encoding="utf-8")

    # --- cache configuration helpers ------------------------------------------
    def config_dynamic():
        return make_cache_config(cache_dit, threshold=args.threshold,
                                 warmup=warmup, steps=steps)

    def config_static(mask):
        return make_cache_config(cache_dit, threshold=args.threshold,
                                 warmup=warmup, steps=steps, mask=mask)

    # Cache state is tracked by "kind" so arm switches always reconfigure,
    # while repeated calls within one arm can skip re-enabling when
    # --no-reset-every-call is given.
    cache_state = {"kind": None}  # None | "dynamic" | ("static", tuple(mask))

    def set_cache(kind, cfg_fn):
        """Full cache-state reset: disable + enable (cache-dit issue 1482 guard).

        With the default --reset-every-call this runs before every cached call;
        otherwise only when the desired state differs from the current one.
        """
        if kind == cache_state["kind"] and not (reset_every_call and kind is not None):
            return
        disable_cache(cache_dit, pipe)
        cache_state["kind"] = None
        if kind is not None:
            enable_cache(cache_dit, pipe, cfg_fn())
            cache_state["kind"] = kind

    # --- manifest indexes of earlier arms (for E/F/R masks) -------------------
    def arm_lines(arm):
        return [l for l in manifest_lines
                if l.get("arm") == arm and l.get("variant") == args.variant]

    def source_skipped(src_arm, composition, sid):
        """skipped_steps recorded for (src_arm, composition, sid); errors with
        a clear message when the source arm has not been run."""
        for l in arm_lines(src_arm):
            if l.get("composition") == composition and l.get("sample_id") == sid:
                return list(l.get("skipped_steps") or [])
        raise SystemExit(
            f"arm needs {src_arm} results for sample {sid} "
            f"composition {composition}, but none are recorded; run the arms "
            f"in canonical order ({common.DEFAULT_ARMS}) so source arms "
            f"complete first")

    def replay_mask(src_arm, composition, sid):
        """(mask, source skipped steps) replaying a recorded dynamic run; the
        source schedule is recorded on the row."""
        skipped = source_skipped(src_arm, composition, sid)
        if skipped and min(skipped) < warmup:
            raise SystemExit(
                f"{src_arm} skipped steps {skipped} include warmup steps "
                f"(< {warmup}); refusing to build a replay mask")
        return common.mask_from_skipped(steps, skipped), skipped

    e_mask_cache = {}

    def arm_e_mask():
        """Static mask for arm E: computed-step count matched to the mean of
        C. Requires EXACTLY all C samples, else error."""
        if "mask" in e_mask_cache:
            return e_mask_cache["mask"]
        c_lines = arm_lines("C")
        try:
            mask = common.e_mask_from_c_rows(c_lines, sample_ids, steps, warmup)
        except ValueError as e:
            raise SystemExit(
                f"arm E cannot build its static mask: {e}; run arm C first "
                f"(canonical order {common.DEFAULT_ARMS})")
        c_values = [l["steps_computed"] for l in c_lines]
        print(f"[bench] arm E static mask: {sum(mask)}/{steps} computed steps "
              f"(mean of C = {sum(c_values) / len(c_values):.2f}): {mask}")
        e_mask_cache["mask"] = mask
        return mask

    def batch_cache_spec(arm, batch):
        """(kind, cfg_fn, steps_mask, use_shadow, source_skipped) for one
        batch of one arm. source_skipped is the source schedule recorded on
        the manifest row: the D skipped steps for F, the C
        schedule for R; arm E records its mask in steps_mask instead."""
        if arm in ("A", "B"):
            return None, None, None, False, None
        if arm in ("C", "D"):
            return "dynamic", config_dynamic, None, (arm == "D"), None
        if arm == "E":
            mask, src = arm_e_mask(), None
        elif arm == "F":
            mask, src = replay_mask("D", batch["composition"],
                                    batch["sample_ids"][0])
        else:  # arm R
            mask, src = replay_mask("C", None, batch["sample_ids"][0])
        return (("static", tuple(mask)),
                (lambda m=mask: config_static(m)), mask, False, src)

    # --- one batch ------------------------------------------------------------
    def run_batch(arm, batch, kind, cfg_fn, use_shadow, timed, steps_mask,
                  replay_source=None, source_skipped=None):
        set_cache(kind, cfg_fn)
        batch_ids = batch["sample_ids"]
        comp_idx = batch["composition"]
        batch_idx = batch["batch_index"]
        shadow = install_shadow(pipe, args.threshold) if (use_shadow and timed) else None
        try:
            batch_latents = torch.cat([latents[sid] for sid in batch_ids], dim=0)
            assert tuple(batch_latents.shape) == (len(batch_ids),) + tuple(packed_shape), (
                f"batched latent shape {tuple(batch_latents.shape)} != "
                f"{(len(batch_ids),) + tuple(packed_shape)}")
            # generated and packed on CPU per sample above; move to the model's
            # device/dtype here so we do not depend on diffusers' internal casting
            batch_latents = batch_latents.to(device=args.device,
                                             dtype=pipe.transformer.dtype)
            batch_prompts = [sample_by_id[sid]["prompt"] for sid in batch_ids]
            if timed and is_cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = call_pipeline(
                pipe,
                prompt=batch_prompts,
                num_inference_steps=steps,
                guidance_scale=guidance,
                height=height,
                width=width,
                latents=batch_latents,
                output_type="pil",
            )
            if timed and is_cuda:
                torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if is_cuda else 0.0

            if kind is not None:
                skipped = read_skipped_steps(pipe, steps)
                if steps_mask is not None:
                    expected_skipped = common.skipped_from_mask(steps_mask)
                    assert skipped == expected_skipped, (
                        f"mask-driven call skipped {skipped} != mask zeros "
                        f"{expected_skipped} (arm {arm})")
                computed = steps - len(skipped)
            else:
                skipped, computed = [], steps
            shadow_rows = None
            if shadow is not None:
                shadow_rows = {sid: rows_for_sample(shadow.records, i)
                               for i, sid in enumerate(batch_ids)}
        finally:
            if shadow is not None:
                shadow.uninstall()

        if not timed:
            return  # warmup call: discard output and stats

        for i, sid in enumerate(batch_ids):
            s = sample_by_id[sid]
            comp_tag = "na" if comp_idx is None else str(comp_idx)
            png_name = f"{arm}__{args.variant}__c{comp_tag}__{sid}.png"
            png_path = os.path.join(png_dir, png_name)
            output.images[i].save(png_path)
            line = {
                "arm": arm,
                "variant": args.variant,
                "composition": comp_idx,
                "sample_id": sid,
                "prompt_id": s["prompt_id"],
                "prompt_index": s["prompt_index"],
                "category": s["category"],
                "seed": s["seed"],
                "latent_seed": s["latent_seed"],
                "prompt": s["prompt"],
                "batch_size": len(batch_ids),
                "batch_index": batch_idx,
                "num_steps": steps,
                "guidance_scale": guidance,
                "height": height,
                "width": width,
                "steps_computed": computed,
                "steps_cached": len(skipped),
                "skipped_steps": skipped,
                "wall_time_sec": wall,
                "peak_vram_mb": round(peak_mb, 1),
                "gpu_name": gpu_name,
                "image": os.path.join("png", png_name),
                "threshold": args.threshold,
                "max_warmup_steps": warmup,
                "reset_every_call": reset_every_call,
                "composition_seed": args.composition_seed,
                "smoke": smoke,
                "versions": versions,
                "revisions": run_config["revisions"],
                "shadow": (shadow_rows or {}).get(sid) if use_shadow else None,
                "steps_mask": list(steps_mask) if steps_mask is not None else None,
                "replay_source": replay_source,
                # the source schedule this derived row was built
                # from (D skipped steps for F, C schedule for R); a resume
                # regenerates the row when the current source differs.
                "source_skipped_steps": source_skipped,
            }
            manifest_f.write(json.dumps(line) + "\n")
            manifest_lines.append(line)
        manifest_f.flush()
        os.fsync(manifest_f.fileno())
        print(f"[bench] arm {arm} comp {comp_idx} batch {batch_idx} "
              f"({len(batch_ids)} samples): {wall:.2f}s, computed={computed}, "
              f"cached={len(skipped)}")

    # --- run the arms ----------------------------------------------------------
    for arm in arms:
        arm_pending = [b for b in plan["pending"] if b["arm"] == arm]
        if not arm_pending:
            print(f"[bench] arm {arm}: nothing to do (all batches complete)")
            continue

        # one untimed warmup call per arm before any timing
        warm = arm_pending[0]
        w_kind, w_cfg, w_mask, w_shadow, w_src = batch_cache_spec(arm, warm)
        print(f"[bench] arm {arm}: warmup call ({len(warm['sample_ids'])} samples, untimed)")
        run_batch(arm, warm, w_kind, w_cfg, w_shadow, timed=False,
                  steps_mask=w_mask,
                  replay_source=({"arm": "D", "composition": warm["composition"]}
                                 if arm == "F" else
                                 ({"arm": "C"} if arm == "R" else None)),
                  source_skipped=w_src)

        for batch in arm_pending:
            kind, cfg_fn, steps_mask, use_shadow, src = batch_cache_spec(arm, batch)
            replay_source = ({"arm": "D", "composition": batch["composition"]}
                             if arm == "F" else
                             ({"arm": "C"} if arm == "R" else None))
            run_batch(arm, batch, kind, cfg_fn, use_shadow, timed=True,
                      steps_mask=steps_mask, replay_source=replay_source,
                      source_skipped=src)

    manifest_f.close()
    print(f"[bench] done. manifest: {manifest_path}")


if __name__ == "__main__":
    main()
