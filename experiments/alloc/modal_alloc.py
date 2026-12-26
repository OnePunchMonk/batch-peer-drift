#!/usr/bin/env python3
"""Modal launcher for the alloc experiment (experiments/alloc/PREREG.md).

Test 1: does cache-dit skip step 4 on the wrong images? Variant turbo8
(FLUX.1-dev + Turbo LoRA, 8 steps, warmup 2), threshold 0.12, batch 1,
1024px, H100. 32 NEW prompts (experiments/alloc/prompts.json, ids q01..q32;
no prompt repeats bench/prompts.json) x seeds 0,1 = 64 samples. Arms per
sample (same prompt, seed and packed initial latents across all arms):
  A   uncached B=1 (reference)
  C   cached B=1, ordinary gate; the similarity shadow records the step-4
      relative residual diff (the score) next to the skip decision
  S4  static steps mask that skips exactly step 4 (0-based index 4)

Per sample: cost = LPIPS(S4, A). The analysis (policy losses, verdict,
sanity checks, prompt-clustered bootstrap, Spearman, per-sample table) runs
in the SAME GPU function and writes report.json + report.md.

All bench machinery is REUSED by import from bench/ (uploaded into the
image next to this app's files): pipeline call, packed latents, cache
config, static mask, read_skipped_steps, load_lora with its checks, the
similarity shadow. Nothing under bench/ is modified or reimplemented.
"Step 4" is the 0-based step index shared by the shadow's "step" field and
get_cached_steps() (bench/test_integration.py asserts they agree).

Results land in the volume under /cache/results/alloc-turbo8/ (PNGs +
manifest.jsonl appended per sample; resumable: a sample is re-run in full
when any of its three rows or PNGs is missing, and a resume aborts on any
configuration mismatch). --smoke uses /cache/results/alloc-turbo8-smoke/
with 2 samples (first 2 prompts x seed 0) and skips the pass/fail verdict.
The volume is committed after every sample, after the report is written,
and in a try/finally. Cache state is fully reset (disable + re-enable)
before EVERY arm call of EVERY sample.

Setup (once):
  modal secret create huggingface HF_TOKEN=hf_...   # FLUX.1-dev is gated
  modal volume create diffusion-cache-bench          # or create_if_missing

Usage:
  modal run experiments/alloc/modal_alloc.py
  modal run experiments/alloc/modal_alloc.py -- --smoke
  ALLOC_TIMEOUT=3600 modal run experiments/alloc/modal_alloc.py

Download results with:
  modal volume get diffusion-cache-bench /results/alloc-turbo8 ./results/alloc-turbo8
"""

import os
import sys

import modal

# hard timeout for the one GPU function; lower/raise with ALLOC_TIMEOUT
HARD_TIMEOUT_SEC = int(os.environ.get("ALLOC_TIMEOUT", "1300"))

VOLUME_NAME = "diffusion-cache-bench"   # same volume as bench/modal_app.py
CACHE_DIR = "/cache"
RESULTS_DIR = f"{CACHE_DIR}/results"
# --exp name -> (bench variant, prompts file). See ../cutoff/PREREG.md.
EXPERIMENTS = {"alloc-turbo8": ("turbo8", "prompts.json"),
               "alloc-hyper8": ("hyper8", "prompts.json"),
               "parti-turbo8": ("turbo8", "prompts_parti.json"),
               "cutoff-turbo8": ("turbo8", "prompts_r.json")}
REMOTE_BENCH_DIR = "/root/bench"
REMOTE_ALLOC_DIR = "/root/alloc"

ALLOC_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.normpath(os.path.join(ALLOC_DIR, "..", "..", "bench"))

BENCH_FILES = ["bench_common.py", "shadow.py", "run_bench.py"]
ALLOC_FILES = ["prompts.json", "prompts_r.json", "prompts_parti.json",
               "analyze_alloc.py"]

# Same pinned deps as bench/modal_app.py (cache-dit 1.5.1 needs
# diffusers>=0.36.0 and transformers>=4.55.2; torch 2.7.1; peft for LoRA;
# protobuf<6; transitive deps constrained, not over-pinned).
PINNED_DEPS = [
    # direct
    "torch==2.7.1",
    "diffusers==0.36.0",          # cache-dit 1.5.1 requires diffusers>=0.36.0
    "transformers>=4.55.2,<5",    # cache-dit 1.5.1 requires transformers>=4.55.2
    "cache-dit==1.5.1",
    "peft==0.17.1",               # LoRA loading (add peft)
    "lpips==0.1.4",
    # transitive: constrained, not over-pinned
    "torchvision>=0.22.1,<0.23",  # matches torch 2.7.1
    "accelerate>=1.0.0",
    "huggingface_hub>=0.34.0",
    "safetensors>=0.5.0",
    "sentencepiece==0.2.0",      # newer builds need protobuf>=7
    "protobuf<6",
    "pillow>=11.0.0",
    "numpy>=2.0.0",
]

# .env() must come BEFORE add_local_*
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PINNED_DEPS)
    .env({"HF_HOME": f"{CACHE_DIR}/hf"})
)
for _f in BENCH_FILES:
    image = image.add_local_file(os.path.join(BENCH_DIR, _f),
                                 f"{REMOTE_BENCH_DIR}/{_f}")
for _f in ALLOC_FILES:
    image = image.add_local_file(os.path.join(ALLOC_DIR, _f),
                                 f"{REMOTE_ALLOC_DIR}/{_f}")

app = modal.App("alloc-turbo8")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")  # exposes HF_TOKEN

ARMS = ("A", "C", "S4")


@app.function(
    image=image,
    gpu="H100!",
    secrets=[hf_secret],
    volumes={CACHE_DIR: volume},
    timeout=HARD_TIMEOUT_SEC,
    retries=0,
    cpu=8.0,
    memory=65536,  # 64 GB host RAM, same as bench/modal_app.py
)
def run_alloc(smoke=False, exp="alloc-turbo8"):
    """Run the whole alloc experiment on one GPU: load the model once, run
    arms A, C, S4 per sample (full cache-state reset before every call),
    append manifest rows per sample, then analyze and write report.json /
    report.md. Resumable: complete samples (exactly one row per arm plus
    all PNGs present) are skipped; incomplete samples are re-run in full
    after their stale rows are dropped."""
    import json
    import math
    import os
    import sys
    import time

    for p in (REMOTE_BENCH_DIR, REMOTE_ALLOC_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    import diffusers
    import transformers
    import cache_dit
    from huggingface_hub import HfApi
    from diffusers import FluxPipeline

    import bench_common as common
    import run_bench as rb
    import shadow as shadow_mod
    import analyze_alloc as aa

    # --- configuration (PREREG.md; fixed before any run) ------------------
    EXPERIMENT = exp
    VARIANT, prompts_file = EXPERIMENTS[exp]
    variant = common.VARIANTS[VARIANT]
    THRESHOLD = 0.12
    STEP = 4                        # 0-based step index (see module docstring)
    # parti: 100 prompts, one seed (../prompts100/PREREG.md)
    SEEDS = [0] if smoke or exp.startswith("parti") else [0, 1]
    STEPS = variant["steps"]         # 8
    GUIDANCE = variant["guidance"]   # 3.5
    WARMUP = variant["warmup"]       # 2
    HEIGHT = WIDTH = 1024
    DEVICE = "cuda"
    N_BOOT = 2000
    BOOT_SEED = 0

    prompts_path = os.path.join(REMOTE_ALLOC_DIR, prompts_file)
    prompts = common.load_prompts(prompts_path)
    if smoke:
        prompts = prompts[:2]
    samples = common.build_samples(prompts, SEEDS)
    sample_by_id = {s["sample_id"]: s for s in samples}

    out_dir = f"{RESULTS_DIR}/{EXPERIMENT}" + ("-smoke" if smoke else "")
    png_dir = os.path.join(out_dir, "png")
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    os.makedirs(png_dir, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "cache_dit": cache_dit.__version__,
    }
    config = {
        "experiment": EXPERIMENT,
        "variant": VARIANT,
        "smoke": bool(smoke),
        "threshold": THRESHOLD,
        "step": STEP,
        "seeds": list(SEEDS),
        "steps": STEPS,
        "guidance": GUIDANCE,
        "max_warmup_steps": WARMUP,
        "height": HEIGHT,
        "width": WIDTH,
        "batch_size": 1,
        "device": DEVICE,
        "prompts_sha256": common.prompts_hash(prompts_path),
        "versions": versions,
    }
    CONFIG_KEYS = tuple(sorted(config))

    # --- resume: load existing rows, verify config, drop incomplete samples
    lines, dropped_tail = common.load_manifest(manifest_path)
    if dropped_tail:
        print("[alloc] dropped a truncated final manifest line (crash mid-write)")
    for l in lines:
        row_cfg = l.get("config") or {}
        mism = [k for k in CONFIG_KEYS if row_cfg.get(k) != config.get(k)]
        if mism:
            raise SystemExit(
                f"manifest config mismatch on {mism}; refusing to mix "
                f"incompatible results in {out_dir}. Use a fresh results dir.")

    # revisions: reuse the stored rows' when resuming (no network needed);
    # otherwise resolve and pin now (recorded on every row).
    if lines:
        if not lines[0].get("revisions"):
            raise SystemExit(f"{manifest_path} rows carry no revisions; "
                             "cannot resume safely")
        revisions = lines[0]["revisions"]
        for l in lines:
            if l.get("revisions") != revisions:
                raise SystemExit(f"{manifest_path} mixes different revisions; "
                                 "refusing to resume")
    else:
        api = None

        def resolve_revision(repo):
            nonlocal api
            if api is None:
                api = HfApi(token=hf_token)
            return api.model_info(repo).sha

        lora_cfg = variant["lora"]
        revisions = {
            "model": {"repo": variant["model"],
                      "revision": resolve_revision(variant["model"])},
            "lora": ({"repo": lora_cfg["repo"],
                      "revision": resolve_revision(lora_cfg["repo"]),
                      "weight_name": lora_cfg["weight_name"],
                      "scale": lora_cfg["scale"]}
                     if lora_cfg is not None else None),
        }

    def png_exists(rel):
        return bool(rel) and os.path.exists(os.path.join(out_dir, rel))

    by_sid = {}
    for l in lines:
        by_sid.setdefault(l.get("sample_id"), []).append(l)
    complete = set()
    stale_rows = []
    for sid, rows in by_sid.items():
        ok = (sid in sample_by_id
              and {r.get("arm") for r in rows} == set(ARMS)
              and all(sum(1 for r in rows if r.get("arm") == a) == 1
                      for a in ARMS)
              and all(png_exists(r.get("image")) for r in rows))
        if ok:
            complete.add(sid)
        else:
            stale_rows.extend(rows)
    if lines or stale_rows:  # always rewrite: clears a truncated tail
        stale_ids = {id(l) for l in stale_rows}
        lines = [l for l in lines if id(l) not in stale_ids]
        common.write_manifest(manifest_path, lines)  # atomic rewrite
        print(f"[alloc] dropped {len(stale_rows)} stale manifest row(s) from "
              "incomplete or out-of-matrix samples")
    pending = [s for s in samples if s["sample_id"] not in complete]
    print(f"[alloc] {len(complete)} complete samples, {len(pending)} pending")

    import lpips
    # load before generation: a failed weight download must not waste the run
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()

    try:
        if pending:
            # --- pipeline: loaded ONCE for the whole run -------------------
            print(f"[alloc] loading {variant['model']} @ "
                  f"{revisions['model']['revision']}")
            pipe = FluxPipeline.from_pretrained(
                variant["model"], revision=revisions["model"]["revision"],
                torch_dtype=torch.bfloat16, token=hf_token)
            lora_cfg = variant["lora"]
            if lora_cfg is not None:
                print(f"[alloc] loading LoRA {lora_cfg['repo']} @ "
                      f"{revisions['lora']['revision']} "
                      f"({revisions['lora']['weight_name']}, "
                      f"scale={lora_cfg['scale']})")
                rb.load_lora(pipe, lora_cfg["repo"],
                             revisions["lora"]["revision"],
                             revisions["lora"]["weight_name"],
                             lora_cfg["scale"], hf_token)
            pipe.to(DEVICE)
            # sliced VAE decoding; needs an 80GB-class GPU (the default "H100!")
            pipe.vae.enable_slicing()
            pipe.set_progress_bar_config(disable=True)
            gpu_name = (torch.cuda.get_device_name(0)
                        if DEVICE.startswith("cuda") else DEVICE)

            # packed per-sample initial latents (generated on CPU from each
            # sample's latent seed, packed with pipe._pack_latents)
            latents, packed_shape = rb.build_packed_latents(
                torch, pipe, pending, HEIGHT, WIDTH)
            print(f"[alloc] packed latent shape {packed_shape} for "
                  f"{HEIGHT}x{WIDTH} ({len(pending)} pending samples)")

            def run_arm(arm, s, lat):
                """One arm for one sample. FULL cache-state reset (disable,
                then re-enable with the arm's config) before every call, so
                no cache state survives across arms or samples (cache-dit
                issue 1482 guard, as in run_bench.py)."""
                rb.disable_cache(cache_dit, pipe)
                shadow = None
                extra = {}
                if arm == "C":
                    rb.enable_cache(cache_dit, pipe, rb.make_cache_config(
                        cache_dit, threshold=THRESHOLD, warmup=WARMUP,
                        steps=STEPS))
                    shadow = rb.install_shadow(pipe, THRESHOLD)
                elif arm == "S4":
                    mask = common.mask_from_skipped(STEPS, [STEP])
                    rb.enable_cache(cache_dit, pipe, rb.make_cache_config(
                        cache_dit, threshold=THRESHOLD, warmup=WARMUP,
                        steps=STEPS, mask=mask))
                    extra["steps_mask"] = mask
                is_cuda = DEVICE.startswith("cuda")
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    out = rb.call_pipeline(
                        pipe, prompt=s["prompt"],
                        num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                        height=HEIGHT, width=WIDTH, latents=lat,
                        output_type="pil")
                    skipped = ([] if arm == "A"
                               else rb.read_skipped_steps(pipe, STEPS))
                finally:
                    if shadow is not None:
                        shadow.uninstall()
                if is_cuda:
                    torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                           if is_cuda else 0.0)
                if arm == "C":
                    info = aa.extract_step_score(shadow.records, STEP,
                                                 threshold=THRESHOLD)
                    assert info["found"], f"no step-{STEP} shadow record"
                    extra.update({
                        "score": info["score"],
                        "score_below_threshold": info["below"],
                        "score_record_found": info["found"],
                        "shadow": shadow_mod.rows_for_sample(shadow.records, 0),
                    })
                if arm == "S4":
                    expected = common.skipped_from_mask(extra["steps_mask"])
                    assert skipped == expected, (
                        f"mask-driven S4 call skipped {skipped} != mask "
                        f"zeros {expected}")
                return out.images[0], skipped, wall, peak_mb, extra

            # one untimed warmup call per arm (discarded), as in run_bench.py,
            # so first-call algorithm selection cannot perturb the tight
            # sanity tolerances between arms
            warm = pending[0]
            warm_lat = latents[warm["sample_id"]].to(
                device=DEVICE, dtype=pipe.transformer.dtype)
            for arm in ARMS:
                print(f"[alloc] warmup call for arm {arm} (untimed, discarded)")
                run_arm(arm, warm, warm_lat)

            manifest_f = open(manifest_path, "a", encoding="utf-8")
            for s in pending:
                sid = s["sample_id"]
                lat = latents[sid].to(device=DEVICE,
                                      dtype=pipe.transformer.dtype)
                rows = []
                for arm in ARMS:
                    img, skipped, wall, peak_mb, extra = run_arm(arm, s, lat)
                    png_name = f"{arm}__{sid}.png"
                    img.save(os.path.join(png_dir, png_name))
                    row = {
                        "arm": arm,
                        "experiment": EXPERIMENT,
                        "variant": VARIANT,
                        "sample_id": sid,
                        "prompt_id": s["prompt_id"],
                        "prompt_index": s["prompt_index"],
                        "category": s["category"],
                        "seed": s["seed"],
                        "latent_seed": s["latent_seed"],
                        "prompt": s["prompt"],
                        "num_steps": STEPS,
                        "guidance_scale": GUIDANCE,
                        "height": HEIGHT,
                        "width": WIDTH,
                        "batch_size": 1,
                        "steps_computed": STEPS - len(skipped),
                        "steps_cached": len(skipped),
                        "skipped_steps": skipped,
                        "wall_time_sec": wall,
                        "peak_vram_mb": round(peak_mb, 1),
                        "gpu_name": gpu_name,
                        "image": os.path.join("png", png_name),
                        "smoke": bool(smoke),
                        "revisions": revisions,
                        "config": config,
                    }
                    row.update(extra)
                    rows.append(row)
                for row in rows:
                    manifest_f.write(json.dumps(row) + "\n")
                manifest_f.flush()
                os.fsync(manifest_f.fileno())
                lines.extend(rows)
                volume.commit()  # periodic commit: keep every finished sample
                c_row = next(r for r in rows if r["arm"] == "C")
                print(f"[alloc] {sid}: C skipped={c_row['skipped_steps']} "
                      f"score={c_row.get('score')}")
            manifest_f.close()
            rb.disable_cache(cache_dit, pipe)
        else:
            gpu_name = lines[0].get("gpu_name") if lines else None

        # --- analysis (same function; needs only the PNGs + manifest) ------
        lines, dropped_tail = common.load_manifest(manifest_path)
        if dropped_tail:
            raise SystemExit(f"{manifest_path} has a truncated final line "
                             "after the run; refusing to analyze")
        errors = []
        for s in samples:
            sid = s["sample_id"]
            rows = [l for l in lines if l.get("sample_id") == sid]
            for a in ARMS:
                a_rows = [r for r in rows if r.get("arm") == a]
                if len(a_rows) != 1:
                    errors.append(f"{sid}: arm {a} has {len(a_rows)} row(s), "
                                  "expected exactly 1")
                elif not png_exists(a_rows[0].get("image")):
                    errors.append(f"{sid}: arm {a} PNG missing")
        extra_sids = sorted({l.get("sample_id") for l in lines}
                            - {s["sample_id"] for s in samples})
        if extra_sids:
            errors.append(f"unexpected samples in manifest: {extra_sids}")
        if errors:
            raise SystemExit("incomplete results matrix; refusing to analyze:\n  "
                             + "\n  ".join(errors))

        import lpips
        import numpy as np
        from PIL import Image


        def load_tensor(rel):
            img = Image.open(os.path.join(out_dir, rel)).convert("RGB")
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        def lpips_xy(x_rel, y_rel):
            """LPIPS(X, Y) in bench/analyze.py notation: X compared against
            reference Y, i.e. loss_fn(Y_tensor, X_tensor)."""
            with torch.no_grad():
                v = float(loss_fn(load_tensor(y_rel) * 2 - 1,
                                  load_tensor(x_rel) * 2 - 1).item())
            if not math.isfinite(v):
                raise ValueError(f"non-finite LPIPS for {x_rel} vs {y_rel}")
            return v

        alloc_rows = []
        for s in samples:
            sid = s["sample_id"]
            rec = {l.get("arm"): l for l in lines
                   if l.get("sample_id") == sid}
            a_row, c_row, s4_row = rec["A"], rec["C"], rec["S4"]
            alloc_rows.append({
                "sample_id": sid,
                "prompt_id": s["prompt_id"],
                "seed": s["seed"],
                "score": c_row.get("score"),
                "c_skipped": c_row.get("skipped_steps") or [],
                "s4_skipped": s4_row.get("skipped_steps") or [],
                "cost": lpips_xy(s4_row["image"], a_row["image"]),    # LPIPS(S4, A)
                "lpips_c_s4": lpips_xy(c_row["image"], s4_row["image"]),  # LPIPS(C, S4)
                "lpips_c_a": lpips_xy(c_row["image"], a_row["image"]),    # LPIPS(C, A)
            })

        report_config = dict(config)
        report_config.update({
            "revisions": revisions,
            "gpu_name": gpu_name,
            "results_dir": out_dir,
            "n_boot": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        })
        report = aa.build_report(alloc_rows, report_config, smoke=smoke,
                                 n_boot=N_BOOT, seed=BOOT_SEED,
                                 threshold=THRESHOLD, step=STEP)
        tmp_path = os.path.join(out_dir, "report.json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        os.replace(tmp_path, os.path.join(out_dir, "report.json"))
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(aa.render_report_md(report))
        volume.commit()
        verdict = (report.get("verdict") or {}).get("verdict")
        print(f"[alloc] report written to {out_dir} "
              f"(verdict: {verdict or 'skipped (smoke)'}, "
              f"run_valid: {report.get('run_valid')})")
        return out_dir
    finally:
        volume.commit()


@app.local_entrypoint()
def main(*args):
    """Local entrypoint: forwards CLI flags (only --smoke is supported)."""
    argv = list(args)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if any(a == "--hf-token" or a.startswith("--hf-token=") for a in argv):
        raise SystemExit(
            "--hf-token is not accepted here; the HF token comes from the "
            "Modal secret 'huggingface'")
    exp = "alloc-turbo8"
    if "--exp" in argv:
        j = argv.index("--exp")
        exp = argv[j + 1]
        argv = argv[:j] + argv[j + 2:]
    if exp not in EXPERIMENTS:
        raise SystemExit(f"unknown --exp {exp}; choose from {sorted(EXPERIMENTS)}")
    unknown = [a for a in argv if a != "--smoke"]
    if unknown:
        raise SystemExit(f"unknown argument(s): {unknown}; only --smoke is "
                         "supported")
    smoke = "--smoke" in argv
    print(f"[alloc] gpu=H100! timeout={HARD_TIMEOUT_SEC}s smoke={smoke}")
    out_dir = run_alloc.remote(smoke=smoke, exp=exp)
    print(f"[alloc] results: {out_dir}")
