#!/usr/bin/env python3
"""Reusable diagnostic: does a cache-dit batch skip decision hurt individual prompts?

Given any diffusers pipeline id, a cache-dit threshold and 2..N prompts, run
each prompt alone (B=1), all prompts in one batch, and the reversed batch,
then replay each prompt alone with the batch's skip schedule as a static
steps mask. Print per prompt: solo skipped steps, batched skipped steps,
flips (XOR over eligible non-warmup steps), and the LPIPS / pixel difference
between the solo output and the solo replay of the batched schedule. A final
solo pass (batch size 1 -> N -> 1) verifies the cache state is fully reset
between calls: the two solo results must be identical (cache-dit issue 1482
stale-state check).

All cache mechanics reuse run_bench.py's factored functions
(make_cache_config / enable_cache / disable_cache / read_skipped_steps /
call_pipeline) and bench_common's mask helpers -- no duplication. The core
(`diagnose`) takes an injected `call_fn`, so the CPU test
(bench/test_batch_check.py) drives it with the tiny pipeline from
test_integration.py.

Per-prompt noise matching: the CLI passes one torch.Generator per prompt
(prompt i uses seed*1000 + i); diffusers' prepare_latents accepts a list of
generators (one per batch row, verified against .ref/diffusers
pipelines/flux/pipeline_flux.py) and randn_tensor draws each row from its own
generator, so a prompt sees the same initial noise solo, in the batch and in
the reversed batch.

Example:
  python bench/batch_check.py --pipeline black-forest-labs/FLUX.1-dev \
      --threshold 0.12 --steps 28 --max-warmup-steps 8 \
      --prompt "a cat" --prompt "a dog" --prompt "a red car" --prompt "a face"
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as common
import run_bench


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def count_flips(skipped_a, skipped_b, warmup, num_steps):
    """Number of eligible (non-warmup) steps where two skip schedules
    disagree (XOR of step membership)."""
    a = {int(s) for s in (skipped_a or [])}
    b = {int(s) for s in (skipped_b or [])}
    return sum(1 for s in range(int(warmup), int(num_steps))
               if (s in a) != (s in b))


def _to_array(img):
    """PIL image / numpy array / torch tensor -> float32 HWC numpy array.

    PIL images become HWC float in [0, 1]; tensors keep their raw values
    (e.g. latents) with a leading batch dim squeezed, and 3-channel CHW
    tensors are transposed to HWC so the LPIPS gate recognizes them."""
    if hasattr(img, "convert"):  # PIL.Image.Image
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if hasattr(img, "detach"):  # torch tensor
        arr = img.detach().cpu().numpy()
    else:
        arr = np.asarray(img)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.moveaxis(arr, 0, -1)  # CHW -> HWC
    return arr


def compare_pair(img_a, img_b, loss_fn=None, device="cpu"):
    """Pixel difference between two single outputs, plus LPIPS when both are
    RGB images of at least 64px and a loss_fn is available.

    Returns {"pixel_mean_abs", "pixel_max_abs", "lpips" (float or None)}."""
    a = _to_array(img_a)
    b = _to_array(img_b)
    if a.shape != b.shape:
        raise ValueError(f"output shapes differ: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    out = {"pixel_mean_abs": float(diff.mean()),
           "pixel_max_abs": float(diff.max()),
           "lpips": None}
    if (loss_fn is not None and a.ndim == 3 and a.shape[-1] == 3
            and min(a.shape[0], a.shape[1]) >= 64):
        import torch
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            out["lpips"] = float(loss_fn(ta * 2 - 1, tb * 2 - 1).item())
    return out


def _output_item(output, index):
    """One batch row of a pipeline output (PIL list, numpy or tensor)."""
    images = output.images if hasattr(output, "images") else output[0]
    return images[index]


# ---------------------------------------------------------------------------
# Core diagnostic (pipeline-agnostic; call_fn is injected)
# ---------------------------------------------------------------------------

def diagnose(pipe, cache_dit, call_fn, n_prompts, *, threshold, warmup, steps,
             device="cpu", loss_fn=None):
    """Run the solo / batch / reversed-batch / replay diagnostic.

    `call_fn(indices)` must run one pipeline call for the given prompt
    indices (batch row i aligned with indices[i]) and return the pipeline
    output; the caller wires prompts, per-prompt noise and any extra kwargs
    (e.g. prompt_embeds for the CPU tiny pipeline). Every call is wrapped in
    a full cache-state reset (disable + enable), mirroring run_bench's
    default reset-every-call.

    Returns a dict with per-prompt solo/batch/reversed skipped steps, flips,
    the solo-vs-replay comparison, and the stale-state check result."""
    if n_prompts < 2:
        raise ValueError("need at least 2 prompts")

    def cached_call(indices, mask=None):
        # full cache-state reset between calls (cache-dit issue 1482 guard)
        run_bench.disable_cache(cache_dit, pipe)
        cfg = run_bench.make_cache_config(cache_dit, threshold=threshold,
                                          warmup=warmup, steps=steps, mask=mask)
        run_bench.enable_cache(cache_dit, pipe, cfg)
        try:
            output = call_fn(list(indices))
            skipped = run_bench.read_skipped_steps(pipe, steps)
        finally:
            run_bench.disable_cache(cache_dit, pipe)
        return output, skipped

    all_idx = list(range(n_prompts))

    # 1. each prompt alone (B=1, independent per-request decision)
    solo = []
    for i in all_idx:
        out, skipped = cached_call([i])
        solo.append({"output": out, "skipped": skipped})

    # 2. the batch, and 3. the reversed batch (shared batch decision)
    _, batch_skipped = cached_call(all_idx)
    _, rev_skipped = cached_call(list(reversed(all_idx)))

    # 4. replay each prompt alone with the BATCH's schedule as a static mask
    mask = common.mask_from_skipped(steps, batch_skipped)
    expected_replay_skipped = common.skipped_from_mask(mask)
    prompts_out = []
    for i in all_idx:
        rep_out, rep_skipped = cached_call([i], mask=mask)
        assert rep_skipped == expected_replay_skipped, (
            f"mask-driven replay skipped {rep_skipped} != mask zeros "
            f"{expected_replay_skipped}")
        cmp = compare_pair(_output_item(solo[i]["output"], 0),
                           _output_item(rep_out, 0),
                           loss_fn=loss_fn, device=device)
        prompts_out.append({
            "index": i,
            "solo_skipped": list(solo[i]["skipped"]),
            "batch_skipped": list(batch_skipped),
            "reversed_skipped": list(rev_skipped),
            "flips_batch": count_flips(solo[i]["skipped"], batch_skipped,
                                       warmup, steps),
            "flips_reversed": count_flips(solo[i]["skipped"], rev_skipped,
                                          warmup, steps),
            "replay": cmp,
        })

    # 5. stale-state check: batch size 1 -> N -> 1 must give identical solos
    stale_per_prompt = []
    for i in all_idx:
        out2, _ = cached_call([i])
        cmp = compare_pair(_output_item(solo[i]["output"], 0),
                           _output_item(out2, 0))
        stale_per_prompt.append({
            "index": i,
            "identical": bool(cmp["pixel_max_abs"] == 0.0),
            "pixel_max_abs": cmp["pixel_max_abs"],
        })
    stale = {"identical": all(p["identical"] for p in stale_per_prompt),
             "per_prompt": stale_per_prompt}

    return {"n_prompts": n_prompts, "threshold": float(threshold),
            "warmup": int(warmup), "steps": int(steps),
            "batch_skipped": list(batch_skipped),
            "reversed_skipped": list(rev_skipped),
            "prompts": prompts_out, "stale_state": stale}


def print_result(result, prompts):
    """Print the per-prompt diagnostic table."""
    print(f"threshold={result['threshold']} warmup={result['warmup']} "
          f"steps={result['steps']} prompts={result['n_prompts']}")
    print(f"batch skipped steps:          {result['batch_skipped']}")
    print(f"reversed batch skipped steps: {result['reversed_skipped']}")
    for entry in result["prompts"]:
        i = entry["index"]
        rep = entry["replay"]
        lp = f"{rep['lpips']:.6f}" if rep.get("lpips") is not None else "n/a"
        print(f"[{i}] {prompts[i]!r}")
        print(f"    solo skipped:     {entry['solo_skipped']}")
        print(f"    batched skipped:  {entry['batch_skipped']}  "
              f"(flips vs solo: {entry['flips_batch']})")
        print(f"    reversed skipped: {entry['reversed_skipped']}  "
              f"(flips vs solo: {entry['flips_reversed']})")
        print(f"    solo vs solo-replay of the batch schedule: LPIPS={lp} "
              f"pixel_mean_abs={rep['pixel_mean_abs']:.6f} "
              f"pixel_max_abs={rep['pixel_max_abs']:.6f}")
    st = result["stale_state"]
    verdict = "IDENTICAL" if st["identical"] else "MISMATCH (stale state!)"
    print(f"stale-state check (batch size 1 -> {result['n_prompts']} -> 1): "
          f"{verdict}")
    for p in st["per_prompt"]:
        if not p["identical"]:
            print(f"    prompt {p['index']}: pixel_max_abs="
                  f"{p['pixel_max_abs']:.6f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pipeline", required=True,
                   help="any diffusers pipeline id (e.g. "
                        "black-forest-labs/FLUX.1-dev)")
    p.add_argument("--prompt", action="append", default=[],
                   help="prompt text; repeat 2..N times")
    p.add_argument("--threshold", type=float, default=common.DEFAULT_THRESHOLD,
                   help="DBCache residual_diff_threshold (default 0.12)")
    p.add_argument("--steps", type=int, default=28,
                   help="num_inference_steps (default 28; must match the "
                        "value passed to the pipeline)")
    p.add_argument("--max-warmup-steps", type=int, default=None,
                   help="DBCache max_warmup_steps; default: the library "
                        "default (8). Must be < steps; 8-step pipelines need "
                        "warmup 2.")
    p.add_argument("--guidance", type=float, default=None,
                   help="guidance scale (default: the pipeline's own)")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--seed", type=int, default=0,
                   help="base seed; prompt i uses seed*1000 + i")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default=None,
                   choices=["float32", "float16", "bfloat16"],
                   help="default: bfloat16 on cuda, float32 on cpu")
    p.add_argument("--output-type", default="pil",
                   choices=["pil", "np", "pt", "latent"],
                   help="pipeline output_type (default pil; 'latent' skips "
                        "the VAE decode and LPIPS)")
    p.add_argument("--revision", default=None, help="pin HF revision")
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    return p.parse_args(argv)


def build_call_fn(pipe, prompts, *, steps, guidance=None, height=None,
                 width=None, seed=0, output_type="pil"):
    """call_fn(indices) runs the pipeline for those prompt indices with one
    generator per prompt (prompt i uses seed*1000 + i), so each prompt sees
    identical initial noise solo, in the batch and in the reversed batch
    (diffusers prepare_latents accepts a list of generators, one per row)."""
    import torch

    def call_fn(indices):
        indices = list(indices)
        generators = [torch.Generator(device="cpu").manual_seed(
            int(seed) * 1000 + i) for i in indices]
        generator = generators[0] if len(generators) == 1 else generators
        kwargs = {"prompt": [prompts[i] for i in indices],
                  "num_inference_steps": int(steps),
                  "output_type": output_type,
                  "generator": generator}
        if guidance is not None:
            kwargs["guidance_scale"] = float(guidance)
        if height is not None:
            kwargs["height"] = int(height)
        if width is not None:
            kwargs["width"] = int(width)
        return run_bench.call_pipeline(pipe, **kwargs)

    return call_fn


def main(argv=None):
    args = parse_args(argv)
    if len(args.prompt) < 2:
        raise SystemExit("pass at least 2 --prompt flags (2..N prompts)")

    import torch
    import diffusers
    import cache_dit

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available; pass --device cpu")
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[
        args.dtype or ("bfloat16" if device.startswith("cuda") else "float32")]

    print(f"[batch_check] loading {args.pipeline}"
          + (f" @ {args.revision}" if args.revision else ""))
    pipe = diffusers.DiffusionPipeline.from_pretrained(
        args.pipeline, revision=args.revision, torch_dtype=dtype,
        token=args.hf_token)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    warmup = args.max_warmup_steps
    if warmup is None:
        warmup = cache_dit.DBCacheConfig().max_warmup_steps
    if warmup >= args.steps:
        raise SystemExit(
            f"max_warmup_steps={warmup} >= steps={args.steps}: DBCache would "
            f"never cache (all steps are warmup). Pass --max-warmup-steps "
            f"< {args.steps} (8-step pipelines need warmup 2).")

    call_fn = build_call_fn(pipe, args.prompt, steps=args.steps,
                            guidance=args.guidance, height=args.height,
                            width=args.width, seed=args.seed,
                            output_type=args.output_type)
    loss_fn = None
    if args.output_type == "pil":
        try:
            import lpips
            loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device)
        except ImportError:
            print("warning: lpips not installed; reporting pixel "
                  "differences only", file=sys.stderr)

    result = diagnose(pipe, cache_dit, call_fn, len(args.prompt),
                      threshold=args.threshold, warmup=warmup,
                      steps=args.steps, device=device, loss_fn=loss_fn)
    print_result(result, args.prompt)
    if not result["stale_state"]["identical"]:
        raise SystemExit("FAIL: stale cache state across batch sizes "
                         "(cache-dit issue 1482); the two solo passes differ")


if __name__ == "__main__":
    main()
