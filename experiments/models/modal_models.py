#!/usr/bin/env python3
"""Modal launcher for the models experiment (experiments/models/PREREG.md).

Test 6: does the flipped rule hold on Krea 2 and Ideogram 4.6? Preregistered
before any run; no threshold, step, k or metric changes after seeing results.

Per model (PREREG table, fixed before any run):
  krea2     krea/Krea-2-Turbo           8 steps, tested step 4 (0-based),
            blocks = pipe.transformer.transformer_blocks, Krea2Pipeline
  ideogram  ideogram-ai/Ideogram-4.6-dev  12 steps, tested step 6 (0-based),
            blocks = pipe.transformer.layers, Ideogram46Pipeline

1024px, batch 1, H100, warmup 2, F1B0 (run_bench.make_cache_config builds
Fn_compute_blocks=1, Bn_compute_blocks=0), guidance 0.0 passed for Krea Turbo,
pipeline default for Ideogram. Prompts experiments/alloc/prompts.json
x seeds 0,1 = 64 samples, plain text.

Arms per sample (same prompt and same initial noise across arms: a fresh
torch.Generator seeded with the sample's latent_seed for EVERY call):
  A  uncached (reference)
  C  cache enabled with residual_diff_threshold 1e-12 (never skips); the
     similarity shadow records the relative residual diff at the tested
     step = the score
  S  static steps mask that skips exactly the tested step

Per sample: cost = LPIPS(S, A). Fixed k = 32 (no dependence on any
threshold). low = skip the 32 lowest scores, high = skip the 32 highest
(flipped), random = 32 * mean(cost) / 64. Loss = sum of cost over skipped /
n. PASS (flipped rule holds) iff high <= 0.85 * low AND high <= 0.95 *
random. Also reported: Spearman(score, cost), prompt-clustered bootstrap CI
of high - low, and how many scores fall below 0.12.

Invalid run if: any C image differs from A by LPIPS > 0.001; any S call did
not skip exactly the tested step; any score missing.

All bench/alloc machinery is REUSED by import (nothing under bench/ or
experiments/alloc/ is modified or reimplemented): bench_common (prompts,
samples, masks, manifest IO), run_bench (make_cache_config, enable_cache,
disable_cache, read_skipped_steps, call_pipeline, install_shadow), shadow
(SimilarityShadow, rows_for_sample), analyze_alloc (extract_step_score,
spearman, percentile, _finite). analyze_alloc.bootstrap_ci itself is NOT
reusable verbatim -- its k is threshold-dependent (alloc PREREG) while this
PREREG fixes k = 32 -- so bootstrap_high_minus_low below mirrors its
prompt-clustered resampling and reuses its percentile helper and
fixed_k_losses with the fixed-k statistic.

cache-dit is enabled by passing a fresh cache_dit.BlockAdapter
(ForwardPattern.Pattern_3, check_forward_pattern=False) to
cache_dit.enable_cache with the arm's DBCacheConfig. Cache state is fully reset
before EVERY call, so no state leaks between calls. Results: results/krea2, results/ideogram.

The pipeline call fails loudly unless: the __call__ signature has
num_inference_steps/generator/height/width/output_type; num_inference_steps
is passed; the observed number of transformer forward calls equals the step
count; arm S skipped exactly the tested step.

Results land in the volume under /cache/results/models-<name>/ (PNGs +
manifest.jsonl appended per sample; resumable: a sample is re-run in full
when any of its three rows or PNGs is missing, and a resume aborts on any
configuration mismatch). --smoke uses /cache/results/models-<name>-smoke/
with 2 samples (first 2 prompts x seed 0) and skips the verdict (and the
fixed-k policies, which need n >= k = 32). The volume is committed after
every sample, after the report is written, and in a try/finally. report.json
and report.md are written in the SAME GPU function as generation.

Licences are restrictive: publish metrics only, no images (PREREG).

Setup (once):
  modal secret create huggingface HF_TOKEN=hf_...
  modal volume create diffusion-cache-bench          # or create_if_missing

Usage:
  modal run experiments/models/modal_models.py -- --model krea2
  modal run experiments/models/modal_models.py -- --model ideogram
  modal run experiments/models/modal_models.py -- --model krea2 --smoke
  MODELS_TIMEOUT=3000 modal run experiments/models/modal_models.py -- --model ideogram

Download results with:
  modal volume get diffusion-cache-bench /results/models-krea2 ./results/models-krea2
"""

import importlib
import json
import math
import os
import random
import sys
from collections import defaultdict

import modal

# hard timeout for the one GPU function; lower/raise with MODELS_TIMEOUT
HARD_TIMEOUT_SEC = int(os.environ.get("MODELS_TIMEOUT", "1500"))

VOLUME_NAME = "diffusion-cache-bench"   # same volume as bench/modal_app.py
CACHE_DIR = "/cache"
RESULTS_DIR = f"{CACHE_DIR}/results"

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.normpath(os.path.join(MODELS_DIR, "..", "..", "bench"))
ALLOC_DIR = os.path.normpath(os.path.join(MODELS_DIR, "..", "alloc"))
REMOTE_BENCH_DIR = "/root/bench"
REMOTE_ALLOC_DIR = "/root/alloc"

BENCH_FILES = ["bench_common.py", "shadow.py", "run_bench.py"]
ALLOC_FILES = ["prompts.json", "prompts_parti.json", "analyze_alloc.py"]

# analyze_alloc is stdlib-only, so it imports cleanly both locally (app
# definition) and in the container (where the files live under /root/alloc).
for _p in (ALLOC_DIR, REMOTE_ALLOC_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_alloc as aa  # noqa: E402  (reused: spearman, percentile,
                             # _finite, extract_step_score)

# Pinned deps per TASK.md. diffusers comes from a git commit, so the image
# needs git (apt) before pip runs; .env() must come BEFORE add_local_*.
PINNED_DEPS = [
    "cache-dit==1.5.11",
    "torch==2.8.0",
    "torchvision==0.23.0",
    "diffusers @ git+https://github.com/huggingface/diffusers@0fe91f0368fa636e43701120873fd4270a2e0915",
    "transformers>=5.18.0,<6",
    "accelerate",
    "sentencepiece",
    "protobuf",
    "huggingface_hub",
    "lpips==0.1.4",
    "pillow",
    "numpy",
    "peft",
]

# PREREG.md model table (fixed before any run).
MODELS = {
    "krea2": {
        "repo": "krea/Krea-2-Turbo",
        "pipeline_class": "Krea2Pipeline",
        # default is 4.5 (CFG, two forwards per step); Turbo runs without CFG
        "call_kwargs": {"guidance_scale": 0.0},
        "steps": 8,
        "step": 4,                     # 0-based tested step
        "blocks_attr": "transformer_blocks",  # pipe.transformer.transformer_blocks
    },
    "zimage": {
        "repo": "Tongyi-MAI/Z-Image-Turbo",
        "pipeline_class": "ZImagePipeline",
        # default is 5.0 (CFG); Turbo runs without it
        "call_kwargs": {"guidance_scale": 0.0},
        "steps": 8,
        "step": 4,
        "blocks_attr": "layers",
    },
    # ../prompts100/PREREG.md: 100 public prompts, one seed, k = 50
    "zimage-parti": {
        "repo": "Tongyi-MAI/Z-Image-Turbo",
        "pipeline_class": "ZImagePipeline",
        "call_kwargs": {"guidance_scale": 0.0},
        "steps": 8,
        "step": 4,
        "blocks_attr": "layers",
        "prompts_file": "prompts_parti.json",
        "seeds": [0],
        "k": 50,
    },
    # ../prompts100/PREREG.md, second round: same 100 prompts, one seed, k = 50.
    # "adapter": use cache-dit's own adapter for the model (module, function).
    "ernie-parti": {
        "repo": "baidu/ERNIE-Image-Turbo",
        "pipeline_class": "ErnieImagePipeline",
        # use_pe rewrites the prompt with a sampled LLM: off, so arms match
        "call_kwargs": {"guidance_scale": 1.0, "use_pe": False},
        "load_kwargs": {"pe": None, "pe_tokenizer": None},
        "adapter": ("ernie_image", "ernie_image_adapter"),
        "steps": 8,
        "step": 4,
        "blocks_attr": "layers",
        "prompts_file": "prompts_parti.json",
        "seeds": [0],
        "k": 50,
    },
    "qwen-parti": {
        "repo": "Qwen/Qwen-Image-2512",
        "pipeline_class": "QwenImagePipeline",
        "call_kwargs": {"true_cfg_scale": 1.0},
        "lora": ("lightx2v/Qwen-Image-2512-Lightning",
                 "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors",
                 "4609161e308ce82018a42c2a0c9b107e865bb751"),
        "forward_pattern": "Pattern_1",
        "lightning_scheduler": True,
        "adapter": ("qwen_image", "qwenimage_adapter"),
        "steps": 8,
        "step": 4,
        "blocks_attr": "transformer_blocks",
        "prompts_file": "prompts_parti.json",
        "seeds": [0],
        "k": 50,
    },
    "ideogram": {
        "repo": "ideogram-ai/Ideogram-4.6-dev",
        "pipeline_class": "Ideogram46Pipeline",
        "steps": 12,
        "step": 6,                     # 0-based tested step
        "blocks_attr": "layers",              # pipe.transformer.layers
    },
}

WARMUP = 2               # PREREG: warmup 2, F1B0
C_THRESHOLD = 1e-12      # PREREG arm C: never skips, records the score
REPORT_BELOW = 0.12      # PREREG: report how many scores fall below 0.12
K_FIXED = 32             # PREREG: fixed k = 32 (no threshold dependence)
HIGH_FACTOR_LOW = 0.85    # PASS condition 1: high <= 0.85 * low
HIGH_FACTOR_RANDOM = 0.95  # PASS condition 2: high <= 0.95 * random
SANITY_TOL = 0.001       # PREREG invalid: any LPIPS(C, A) > 0.001
HEIGHT = WIDTH = 1024    # PREREG: 1024px
SEEDS = [0, 1]           # PREREG: prompts x seeds 0,1 = 64 samples
N_BOOT = 2000
BOOT_SEED = 0
ARMS = ("A", "C", "S")
DEVICE = "cuda"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(*PINNED_DEPS)
    .env({"HF_HOME": f"{CACHE_DIR}/hf"})
)
for _f in BENCH_FILES:
    image = image.add_local_file(os.path.join(BENCH_DIR, _f),
                                 f"{REMOTE_BENCH_DIR}/{_f}")
for _f in ALLOC_FILES:
    image = image.add_local_file(os.path.join(ALLOC_DIR, _f),
                                 f"{REMOTE_ALLOC_DIR}/{_f}")

app = modal.App("models")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")  # exposes HF_TOKEN


# ---------------------------------------------------------------------------
# Fixed-k policy losses (models PREREG: k = 32, no threshold dependence)
# ---------------------------------------------------------------------------

def fixed_k_losses(scores, costs, sample_ids, k=K_FIXED):
    """PREREG policy losses over one sample set with FIXED k.

    low = the k lowest scores (what a "diff < threshold" gate does),
    high = the k highest scores (flipped), random = the exact expectation
    k * mean(cost) / n. A policy's loss = sum of cost over the samples it
    skips / n. Ties break by sample_id ascending, so every policy is
    deterministic; non-finite/None scores rank as +inf (never in `low`,
    first in `high`), mirroring analyze_alloc.policy_losses' ranking.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("fixed_k_losses of an empty sample set")
    if len(costs) != n or len(sample_ids) != n:
        raise ValueError("scores, costs and sample_ids must have equal length")
    if not 0 < int(k) <= n:
        raise ValueError(f"k={k} out of range for n={n}")
    k = int(k)
    scores = [float(s) if aa._finite(s) else None for s in scores]
    costs = [float(c) for c in costs]
    for c in costs:
        if not math.isfinite(c):
            raise ValueError(f"non-finite cost {c!r}")

    def rank_key(i, highest):
        v = scores[i]
        v = float("inf") if v is None else v
        return ((-v) if highest else v, sample_ids[i])

    ascending = sorted(range(n), key=lambda i: rank_key(i, highest=False))
    descending = sorted(range(n), key=lambda i: rank_key(i, highest=True))
    low_idx = ascending[:k]
    high_idx = descending[:k]
    mean_cost = sum(costs) / n
    return {
        "n": n,
        "k": k,
        "mean_cost": mean_cost,
        "low": {
            "loss": sum(costs[i] for i in low_idx) / n,
            "indices": low_idx,
            "sample_ids": [sample_ids[i] for i in low_idx],
        },
        "high": {
            "loss": sum(costs[i] for i in high_idx) / n,
            "indices": high_idx,
            "sample_ids": [sample_ids[i] for i in high_idx],
        },
        "random": {"loss": k * mean_cost / n},
    }


# ---------------------------------------------------------------------------
# Prompt-clustered bootstrap of (high - low), fixed k
# ---------------------------------------------------------------------------

def bootstrap_high_minus_low(rows, k=K_FIXED, n_boot=N_BOOT, seed=BOOT_SEED,
                             alpha=0.05):
    """Prompt-clustered percentile bootstrap CI of (high - low) with the
    FIXED k of the models PREREG.

    Mirrors analyze_alloc.bootstrap_ci's resampling -- clusters are
    prompt_ids drawn with replacement, all samples of a drawn prompt enter
    together (with repetition), preserving within-prompt correlation -- and
    reuses its percentile helper, but each replicate recomputes the FULL
    fixed-k statistic on the resampled multiset via fixed_k_losses (the k
    lowest / k highest scores, both losses with the replicate's own
    denominator). analyze_alloc.bootstrap_ci itself is not reusable verbatim:
    its k is threshold-dependent (alloc PREREG), this PREREG fixes k = 32.
    Deterministic for a given seed. Returns {"statistic", "k", "point",
    "lo", "hi", "n_boot", "seed", "alpha", "n_clusters"}."""
    if not rows:
        raise ValueError("bootstrap of empty rows")
    by_cluster = defaultdict(list)
    for i, r in enumerate(rows):
        by_cluster[r.get("prompt_id")].append(i)
    cluster_ids = sorted(by_cluster)

    def stat(idxs):
        pl = fixed_k_losses(
            [rows[i].get("score") for i in idxs],
            [rows[i].get("cost") for i in idxs],
            [rows[i].get("sample_id") for i in idxs],
            k=min(int(k), len(idxs)))
        return pl["high"]["loss"] - pl["low"]["loss"]

    point = stat(list(range(len(rows))))
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        drawn = [cluster_ids[rng.randrange(len(cluster_ids))]
                 for _ in range(len(cluster_ids))]
        idxs = [i for c in drawn for i in by_cluster[c]]
        boots.append(stat(idxs))
    lo = aa.percentile(boots, 100.0 * alpha / 2.0)
    hi = aa.percentile(boots, 100.0 * (1.0 - alpha / 2.0))
    return {
        "statistic": "high - low (fixed k)",
        "k": int(k),
        "point": point,
        "lo": lo,
        "hi": hi,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_clusters": len(cluster_ids),
    }


# ---------------------------------------------------------------------------
# Report assembly (PREREG verdict + invalid-run conditions)
# ---------------------------------------------------------------------------

def build_report(rows, config, smoke=False, k=K_FIXED, n_boot=N_BOOT,
                 seed=BOOT_SEED):
    """Assemble the full report dict (pure).

    PREREG invalid-run conditions (any failure = run invalid): any C image
    differs from A by LPIPS > 0.001; any S call did not skip exactly the
    tested step; any score missing. PASS (flipped rule holds) iff
    high <= 0.85 * low AND high <= 0.95 * random, with fixed k = 32.
    Smoke skips the verdict (and the fixed-k policies, which need n >= k)
    but still reports validity, Spearman, the below-0.12 count and the
    per-sample table."""
    cfg = config or {}
    step = int(cfg.get("step"))
    failures = []
    for r in rows:
        sid = r.get("sample_id")
        score = r.get("score")
        if not aa._finite(score):
            failures.append(f"{sid}: score missing or non-finite ({score!r})")
        v = r.get("lpips_c_a")
        if not aa._finite(v) or float(v) > SANITY_TOL:
            failures.append(f"{sid}: LPIPS(C, A) = {v!r} > {SANITY_TOL} "
                            "(PREREG: invalid run)")
        s_skipped = sorted(int(s) for s in (r.get("s_skipped") or []))
        if s_skipped != [step]:
            failures.append(f"{sid}: S skipped {s_skipped} != [{step}] "
                            "(PREREG: invalid run)")
    run_valid = not failures

    scores = [r.get("score") for r in rows]
    costs = [r.get("cost") for r in rows]
    ids = [r.get("sample_id") for r in rows]
    n = len(rows)
    n_below = sum(1 for s in scores
                  if aa._finite(s) and float(s) < REPORT_BELOW)

    def base_per_sample(r):
        score = r.get("score")
        return {
            "sample_id": r.get("sample_id"),
            "prompt_id": r.get("prompt_id"),
            "seed": r.get("seed"),
            "score": float(score) if aa._finite(score) else None,
            "below_threshold": bool(aa._finite(score)
                                    and float(score) < REPORT_BELOW),
            "c_skipped": sorted(int(s) for s in (r.get("c_skipped") or [])),
            "s_skipped": sorted(int(s) for s in (r.get("s_skipped") or [])),
            "cost": float(r.get("cost")),
            "lpips_c_a": float(r.get("lpips_c_a")),
        }

    report = {
        "experiment": cfg.get("experiment"),
        "config": config,
        "n_samples": n,
        "run_valid": run_valid,
        "validity_failures": failures,
        "spearman_score_vs_cost": aa.spearman(scores, costs),
        "score_below_threshold": REPORT_BELOW,
        "n_scores_below_threshold": n_below,
    }
    if smoke or n < int(k):
        report.update({
            "verdict": None,
            "verdict_skipped": True,
            "losses": None,
            "skip_sets": None,
            "bootstrap_high_minus_low": None,
            "policies_skipped_because": (
                "smoke run" if smoke else f"n={n} < fixed k={k}"),
            "per_sample": [base_per_sample(r) for r in rows],
        })
        return report

    pl = fixed_k_losses(scores, costs, ids, k=k)
    low_loss = pl["low"]["loss"]
    high_loss = pl["high"]["loss"]
    random_loss = pl["random"]["loss"]
    c1 = high_loss <= HIGH_FACTOR_LOW * low_loss
    c2 = high_loss <= HIGH_FACTOR_RANDOM * random_loss
    v = {
        "verdict": "PASS" if (c1 and c2) else "FAIL",
        "k": int(k),
        "n": n,
        "low_loss": low_loss,
        "high_loss": high_loss,
        "random_loss": random_loss,
        "condition_1_high_le_factor_low": {
            "factor": HIGH_FACTOR_LOW,
            "holds": bool(c1),
            "high": high_loss,
            "bound": HIGH_FACTOR_LOW * low_loss,
        },
        "condition_2_high_le_factor_random": {
            "factor": HIGH_FACTOR_RANDOM,
            "holds": bool(c2),
            "high": high_loss,
            "bound": HIGH_FACTOR_RANDOM * random_loss,
        },
    }
    if not run_valid:
        v["verdict"] = "INVALID"
        v["invalid_because"] = ("PREREG invalid-run condition(s): "
                                + "; ".join(failures[:10]))
    low_set = set(pl["low"]["indices"])
    high_set = set(pl["high"]["indices"])
    per_sample = []
    for i, r in enumerate(rows):
        entry = base_per_sample(r)
        entry["low_skip"] = i in low_set
        entry["high_skip"] = i in high_set
        per_sample.append(entry)
    report.update({
        "verdict": v,
        "verdict_skipped": False,
        "losses": {
            "low": low_loss,
            "high": high_loss,
            "random": random_loss,
            "mean_cost": pl["mean_cost"],
        },
        "skip_sets": {
            "low": pl["low"]["sample_ids"],
            "high": pl["high"]["sample_ids"],
        },
        "bootstrap_high_minus_low": bootstrap_high_minus_low(
            rows, k=k, n_boot=n_boot, seed=seed),
        "per_sample": per_sample,
    })
    return report


def render_report_md(report):
    """Render a report dict from build_report as markdown (pure)."""
    cfg = report.get("config") or {}
    lines = []
    a = lines.append
    a("# Models experiment report -- does the flipped rule hold on "
      f"{cfg.get('model')}?")
    a("")
    a("Preregistered in `experiments/models/PREREG.md` before any run; no")
    a("threshold, step, k or metric changes after seeing results.")
    a("")
    a("## Configuration")
    a("")
    a(f"- experiment: {report.get('experiment')}")
    a(f"- results dir: {cfg.get('results_dir')}")
    a(f"- model: {cfg.get('model')} ({cfg.get('repo')}, "
      f"{cfg.get('pipeline_class')})")
    a(f"- revisions: {json.dumps(cfg.get('revisions'))}")
    a(f"- steps: {cfg.get('steps')}; tested step: {cfg.get('step')} (0-based); "
      f"warmup: {cfg.get('warmup')}; F1B0 (Fn=1, Bn=0)")
    a(f"- arm C residual_diff_threshold: {cfg.get('c_threshold')} (never "
      f"skips); fixed k: {cfg.get('k')} (no threshold dependence)")
    a(f"- guidance: passed {cfg.get('call_kwargs')}; pipeline default "
      f"{cfg.get('guidance_scale_default')}")
    a(f"- {cfg.get('height')}x{cfg.get('width')}, batch "
      f"{cfg.get('batch_size')}, seeds {cfg.get('seeds')}; samples: "
      f"{report.get('n_samples')}" + (" (SMOKE)" if cfg.get("smoke") else ""))
    a(f"- blocks: pipe.transformer.{cfg.get('blocks_attr')} "
      f"({cfg.get('n_blocks')} blocks), forward_pattern="
      f"{cfg.get('forward_pattern')}, check_forward_pattern=False")
    a(f"- versions: {json.dumps(cfg.get('versions'))}")
    a("")
    a("## Run validity (PREREG invalid-run conditions)")
    a("")
    a(f"- run_valid: {report.get('run_valid')} "
      f"(LPIPS(C, A) <= {SANITY_TOL} for every sample; S skipped exactly "
      f"[{cfg.get('step')}] for every sample; no score missing)")
    for f in report.get("validity_failures") or []:
        a(f"- FAILURE: {f}")
    a("")
    a("## Verdict")
    a("")
    if report.get("verdict_skipped"):
        a(f"Skipped ({report.get('policies_skipped_because')}).")
    else:
        v = report.get("verdict") or {}
        a(f"**{v.get('verdict')}**")
        a("")
        a(f"- k = {v.get('k')} (fixed), n = {v.get('n')}")
        c1 = v.get("condition_1_high_le_factor_low") or {}
        c2 = v.get("condition_2_high_le_factor_random") or {}
        a(f"- condition 1: high ({c1.get('high'):.6f}) <= "
          f"{c1.get('factor')} * low ({c1.get('bound'):.6f}): {c1.get('holds')}")
        a(f"- condition 2: high ({c2.get('high'):.6f}) <= "
          f"{c2.get('factor')} * random ({c2.get('bound'):.6f}): "
          f"{c2.get('holds')}")
        if v.get("invalid_because"):
            a(f"- {v['invalid_because']}")
    a("")
    a("## Policy losses (fixed k; loss = sum of cost over skipped / n)")
    a("")
    L = report.get("losses")
    if L is None:
        a(f"Skipped ({report.get('policies_skipped_because')}).")
    else:
        a("| policy | loss |")
        a("|---|---|")
        a(f"| low (k lowest scores) | {L.get('low'):.6f} |")
        a(f"| high (k highest scores, flipped) | {L.get('high'):.6f} |")
        a(f"| random (exact expectation) | {L.get('random'):.6f} |")
        a(f"| mean cost over all samples | {L.get('mean_cost'):.6f} |")
    a("")
    b = report.get("bootstrap_high_minus_low")
    a("## Prompt-clustered bootstrap 95% CI of (high - low)")
    a("")
    if b is None:
        a(f"Skipped ({report.get('policies_skipped_because')}).")
    else:
        a(f"- point: {b.get('point'):.6f}, CI: [{b.get('lo'):.6f}, "
          f"{b.get('hi'):.6f}] ({b.get('n_boot')} replicates, seed "
          f"{b.get('seed')}, {b.get('n_clusters')} prompt clusters, "
          f"fixed k={b.get('k')})")
    a("")
    sp = report.get("spearman_score_vs_cost")
    a("## Spearman correlation of score vs cost")
    a("")
    a(f"- {sp if sp is None else round(sp, 6)}"
      + (" (undefined: constant input or too few usable pairs)"
         if sp is None else ""))
    a("")
    a("## Scores below 0.12")
    a("")
    a(f"- {report.get('n_scores_below_threshold')} of "
      f"{report.get('n_samples')} scores fall below "
      f"{report.get('score_below_threshold')}")
    a("")
    a("## Per-sample table")
    a("")
    a("| sample | prompt | seed | score | below 0.12 | C skipped | "
      "S skipped | cost | LPIPS(C,A) | low | high |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for t in report.get("per_sample") or []:
        score = t.get("score")
        a(f"| {t.get('sample_id')} | {t.get('prompt_id')} | {t.get('seed')} | "
          f"{score if score is None else round(score, 6)} | "
          f"{t.get('below_threshold')} | {t.get('c_skipped')} | "
          f"{t.get('s_skipped')} | {t.get('cost'):.6f} | "
          f"{t.get('lpips_c_a'):.6f} | {t.get('low_skip')} | "
          f"{t.get('high_skip')} |")
    a("")
    a("Licences are restrictive: publish metrics only, no images (PREREG). "
      "The PNGs under results dir png/ are run artifacts, not for "
      "publication.")
    a("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The one GPU function
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="H100!",
    secrets=[hf_secret],
    volumes={CACHE_DIR: volume},
    timeout=HARD_TIMEOUT_SEC,
    retries=0,
    memory=98304,  # 96 GB host RAM
)
def run_models(model="krea2", smoke=False):
    """Run the whole models experiment on one GPU: load the pipeline once,
    run arms A, C, S per sample (full cache-state reset before every call,
    fresh latent-seeded generator per call), append manifest rows per sample,
    then analyze and write report.json / report.md. Resumable: complete
    samples (exactly one row per arm plus all PNGs present) are skipped;
    incomplete samples are re-run in full after their stale rows are
    dropped."""
    import inspect
    import time

    for p in (REMOTE_BENCH_DIR, REMOTE_ALLOC_DIR, BENCH_DIR, ALLOC_DIR):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    import torch
    import diffusers
    import transformers
    import cache_dit
    from huggingface_hub import HfApi

    import bench_common as common
    import run_bench as rb
    import shadow as shadow_mod

    if model not in MODELS:
        raise SystemExit(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    spec = MODELS[model]
    EXPERIMENT = f"models-{model}"
    STEPS = spec["steps"]
    STEP = spec["step"]
    SEEDS_USED = [0] if smoke else list(spec.get("seeds", SEEDS))

    prompts_path = os.path.join(REMOTE_ALLOC_DIR,
                                spec.get("prompts_file", "prompts.json"))
    prompts = common.load_prompts(prompts_path)
    if smoke:
        prompts = prompts[:2]
    samples = common.build_samples(prompts, SEEDS_USED)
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
        "model": model,
        "repo": spec["repo"],
        "pipeline_class": spec["pipeline_class"],
        "smoke": bool(smoke),
        "steps": STEPS,
        "step": STEP,
        "warmup": WARMUP,
        "c_threshold": C_THRESHOLD,
        "k": spec.get("k", K_FIXED),
        "height": HEIGHT,
        "width": WIDTH,
        "batch_size": 1,
        "seeds": list(SEEDS_USED),
        "blocks_attr": spec["blocks_attr"],
        "forward_pattern": spec.get("forward_pattern", "Pattern_3"),
        **{k: list(spec[k]) if isinstance(spec[k], tuple) else spec[k]
           for k in ("adapter", "lora", "lightning_scheduler", "load_kwargs")
           if k in spec},
        "call_kwargs": spec.get("call_kwargs", {}),
        "prompts_sha256": common.prompts_hash(prompts_path),
        "versions": versions,
    }
    CONFIG_KEYS = tuple(sorted(config))

    # --- resume: load existing rows, verify config, drop incomplete samples
    lines, dropped_tail = common.load_manifest(manifest_path)
    if dropped_tail:
        print("[models] dropped a truncated final manifest line (crash mid-write)")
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

        revisions = {"model": {"repo": spec["repo"],
                               "revision": resolve_revision(spec["repo"])}}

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
        print(f"[models] dropped {len(stale_rows)} stale manifest row(s) from "
              "incomplete or out-of-matrix samples")
    pending = [s for s in samples if s["sample_id"] not in complete]
    print(f"[models] {len(complete)} complete samples, {len(pending)} pending")

    import lpips
    # load before generation: a failed weight download must not waste the run
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()

    try:
        if pending:
            # --- pipeline: loaded ONCE for the whole run -------------------
            pipe_cls = getattr(diffusers, spec["pipeline_class"], None)
            if pipe_cls is None:
                raise RuntimeError(
                    f"diffusers {diffusers.__version__} has no "
                    f"{spec['pipeline_class']}; the pinned diffusers commit "
                    "must provide it. Available pipeline classes: "
                    f"{sorted(n for n in dir(diffusers) if n.endswith('Pipeline'))}")
            print(f"[models] loading {spec['repo']} @ "
                  f"{revisions['model']['revision']} with "
                  f"{spec['pipeline_class']}")
            pipe = pipe_cls.from_pretrained(
                spec["repo"], revision=revisions["model"]["revision"],
                torch_dtype=torch.bfloat16, token=hf_token,
                **spec.get("load_kwargs", {}))
            if spec.get("lightning_scheduler"):
                # values from ModelTC/Qwen-Image-Lightning generate_with_diffusers.py
                pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config({
                    "base_image_seq_len": 256, "base_shift": math.log(3),
                    "invert_sigmas": False, "max_image_seq_len": 8192,
                    "max_shift": math.log(3), "num_train_timesteps": 1000,
                    "shift": 1.0, "shift_terminal": None,
                    "stochastic_sampling": False,
                    "time_shift_type": "exponential", "use_beta_sigmas": False,
                    "use_dynamic_shifting": True,
                    "use_exponential_sigmas": False, "use_karras_sigmas": False})
            if spec.get("lora"):
                repo, weight, rev = spec["lora"]
                pipe.load_lora_weights(repo, weight_name=weight, revision=rev,
                                       token=hf_token)
                adapters = pipe.get_list_adapters()
                if not adapters.get("transformer"):
                    raise RuntimeError(f"LoRA not attached: {adapters}")
                print(f"[models] LoRA {repo}/{weight}: {adapters}")
            pipe.to(DEVICE)
            if hasattr(getattr(pipe, "vae", None), "enable_slicing"):
                pipe.vae.enable_slicing()  # sliced VAE decoding, as in the alloc run
            pipe.set_progress_bar_config(disable=True)
            gpu_name = (torch.cuda.get_device_name(0)
                        if DEVICE.startswith("cuda") else DEVICE)

            # --- call signature: fail loudly unless the protocol is expressible
            call_sig = inspect.signature(pipe.__call__)
            params = call_sig.parameters
            call_sig_str = str(call_sig)
            print(f"[models] {spec['pipeline_class']}.__call__ signature: "
                  f"{call_sig_str}")
            for required in ("num_inference_steps", "generator", "height",
                             "width", "output_type"):
                if required not in params:
                    raise RuntimeError(
                        f"{spec['pipeline_class']}.__call__ has no "
                        f"'{required}' parameter; the preregistered protocol "
                        f"cannot be expressed. Signature: {call_sig_str}")
            guidance_default = None
            g_param = params.get("guidance_scale")
            if (g_param is not None
                    and g_param.default is not inspect.Parameter.empty):
                try:
                    guidance_default = float(g_param.default)
                except (TypeError, ValueError):
                    guidance_default = str(g_param.default)
            print(f"[models] pipeline default guidance_scale (not passed): "
                  f"{guidance_default}")

            # --- block list (PREREG table) ----------------------------------
            blocks = getattr(pipe.transformer, spec["blocks_attr"], None)
            if blocks is None:
                raise RuntimeError(
                    f"pipe.transformer ({type(pipe.transformer).__name__}) "
                    f"has no '{spec['blocks_attr']}' attribute; the PREREG "
                    "block list cannot be built")
            # keep the ModuleList itself: cache-dit swaps it by identity
            if len(blocks) == 0:
                raise RuntimeError(
                    f"pipe.transformer.{spec['blocks_attr']} is empty")
            print(f"[models] block list pipe.transformer."
                  f"{spec['blocks_attr']}: {len(blocks)} blocks")

            def enable_block_cache(*, threshold, mask=None):
                """A fresh BlockAdapter per call, handed to cache_dit.enable_cache
                with the arm's config (cache-dit 1.5.11 enable_cache accepts a
                BlockAdapter). Call AFTER rb.disable_cache."""
                if spec.get("adapter"):
                    module, name = spec["adapter"]
                    adapter = getattr(importlib.import_module(
                        "cache_dit.caching.block_adapters.model_adapters."
                        + module), name)(pipe)
                else:
                    adapter = cache_dit.BlockAdapter(
                        pipe=pipe, transformer=pipe.transformer, blocks=blocks,
                        forward_pattern=cache_dit.ForwardPattern.Pattern_3,
                        check_forward_pattern=False)
                cfg = rb.make_cache_config(cache_dit, threshold=threshold,
                                           warmup=WARMUP, steps=STEPS, mask=mask)
                # one forward per step; otherwise the registry guesses CFG
                cfg.enable_separate_cfg = False
                cache_dit.enable_cache(adapter, cache_config=cfg)
                if getattr(pipe, "_context_manager", None) is None:
                    raise RuntimeError("enable_cache attached no context manager")

            def run_arm(arm, s):
                """One arm for one sample. FULL cache-state reset (disable,
                then re-enable with the arm's config) before every call, so
                no cache state survives across arms or samples. A fresh
                torch.Generator seeded with the sample's latent_seed on every
                call gives A, C and S the same initial noise."""
                rb.disable_cache(cache_dit, pipe)
                if arm == "A":
                    cm = getattr(pipe, "_context_manager", None)
                    tcm = getattr(pipe.transformer, "_context_manager", None)
                    if cm is not None or tcm is not None:
                        raise RuntimeError(
                            f"arm A must be uncached but a cache context "
                            f"manager survived disable_cache (pipe={cm}, "
                            f"transformer={tcm}); state leak between calls")
                shadow = None
                extra = {}
                if arm == "C":
                    enable_block_cache(threshold=C_THRESHOLD)
                    shadow = rb.install_shadow(pipe, C_THRESHOLD)
                elif arm == "S":
                    mask = common.mask_from_skipped(STEPS, [STEP])
                    enable_block_cache(threshold=C_THRESHOLD, mask=mask)
                    extra["steps_mask"] = mask
                # count transformer forward calls at the outermost level
                # (installed after any cache patching) to verify the pipeline
                # honors num_inference_steps
                counter = {"n": 0}

                def count_call(module, args):
                    counter["n"] += 1

                hook = pipe.transformer.register_forward_pre_hook(count_call)
                g = torch.Generator(device="cpu")
                g.manual_seed(int(s["latent_seed"]))
                is_cuda = DEVICE.startswith("cuda")
                if is_cuda:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    out = rb.call_pipeline(
                        pipe, prompt=s["prompt"],
                        num_inference_steps=STEPS,
                        height=HEIGHT, width=WIDTH,
                        generator=g, output_type="pil",
                        **spec.get("call_kwargs", {}))
                    skipped = ([] if arm == "A"
                               else rb.read_skipped_steps(pipe, STEPS))
                finally:
                    hook.remove()
                    if shadow is not None:
                        shadow.uninstall()
                if is_cuda:
                    torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                           if is_cuda else 0.0)
                # TASK.md: the observed number of transformer forward calls
                # must equal the step count; fail loudly otherwise.
                if counter["n"] != STEPS:
                    raise RuntimeError(
                        f"arm {arm} sample {s['sample_id']}: observed "
                        f"{counter['n']} transformer forward calls != "
                        f"num_inference_steps={STEPS} (pipeline default "
                        f"guidance_scale={guidance_default}); the pipeline "
                        "did not honor num_inference_steps as preregistered")
                extra["transformer_forward_calls"] = counter["n"]
                if arm == "C":
                    info = aa.extract_step_score(shadow.records, STEP,
                                                 threshold=C_THRESHOLD)
                    extra.update({
                        "score": info["score"],
                        "score_record_found": info["found"],
                        "shadow": shadow_mod.rows_for_sample(shadow.records, 0),
                    })
                    if not info["found"]:
                        print(f"[models] LOUD: no step-{STEP} shadow record "
                              f"for {s['sample_id']}; score missing "
                              "(PREREG: invalid run)")
                if arm == "S":
                    expected = common.skipped_from_mask(extra["steps_mask"])
                    if skipped != expected or skipped != [STEP]:
                        raise RuntimeError(
                            f"S call for {s['sample_id']} skipped {skipped} "
                            f"!= mask zeros {expected} != [{STEP}] "
                            "(PREREG: invalid run)")
                return out.images[0], skipped, wall, peak_mb, extra

            # one untimed warmup call per arm (discarded), as in the alloc
            # run, so first-call algorithm selection cannot perturb the tight
            # sanity tolerances between arms; the warmup calls exercise every
            # runtime assert early
            warm = pending[0]
            for arm in ARMS:
                print(f"[models] warmup call for arm {arm} (untimed, discarded)")
                run_arm(arm, warm)

            manifest_f = open(manifest_path, "a", encoding="utf-8")
            for s in pending:
                sid = s["sample_id"]
                rows = []
                for arm in ARMS:
                    img, skipped, wall, peak_mb, extra = run_arm(arm, s)
                    png_name = f"{arm}__{sid}.png"
                    img.save(os.path.join(png_dir, png_name))
                    row = {
                        "arm": arm,
                        "experiment": EXPERIMENT,
                        "model": model,
                        "sample_id": sid,
                        "prompt_id": s["prompt_id"],
                        "prompt_index": s["prompt_index"],
                        "category": s["category"],
                        "seed": s["seed"],
                        "latent_seed": s["latent_seed"],
                        "prompt": s["prompt"],
                        "num_steps": STEPS,
                        # pipeline default guidance (not passed); recorded
                        "guidance_scale": spec.get("call_kwargs", {}).get(
                            "guidance_scale", guidance_default),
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
                        "pipeline_call_signature": call_sig_str,
                        "n_blocks": len(blocks),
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
                s_row = next(r for r in rows if r["arm"] == "S")
                print(f"[models] {sid}: C skipped={c_row['skipped_steps']} "
                      f"score={c_row.get('score')} "
                      f"S skipped={s_row['skipped_steps']}")
            manifest_f.close()
            rb.disable_cache(cache_dit, pipe)
        else:
            gpu_name = lines[0].get("gpu_name") if lines else None
            guidance_default = (lines[0].get("guidance_scale")
                                if lines else None)
            call_sig_str = (lines[0].get("pipeline_call_signature")
                            if lines else None)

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

        model_rows = []
        for s in samples:
            sid = s["sample_id"]
            rec = {l.get("arm"): l for l in lines
                   if l.get("sample_id") == sid}
            a_row, c_row, s_row = rec["A"], rec["C"], rec["S"]
            model_rows.append({
                "sample_id": sid,
                "prompt_id": s["prompt_id"],
                "seed": s["seed"],
                "score": c_row.get("score"),
                "c_skipped": c_row.get("skipped_steps") or [],
                "s_skipped": s_row.get("skipped_steps") or [],
                "cost": lpips_xy(s_row["image"], a_row["image"]),     # LPIPS(S, A)
                "lpips_c_a": lpips_xy(c_row["image"], a_row["image"]),  # LPIPS(C, A)
            })

        report_config = dict(config)
        report_config.update({
            "revisions": revisions,
            "gpu_name": gpu_name,
            "guidance_scale_default": guidance_default,
            "pipeline_call_signature": call_sig_str,
            "n_blocks": lines[0].get("n_blocks") if lines else None,
            "results_dir": out_dir,
            "n_boot": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        })
        report = build_report(model_rows, report_config, smoke=smoke,
                             k=config["k"], n_boot=N_BOOT, seed=BOOT_SEED)
        tmp_path = os.path.join(out_dir, "report.json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        os.replace(tmp_path, os.path.join(out_dir, "report.json"))
        with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write(render_report_md(report))
        volume.commit()
        verdict = (report.get("verdict") or {}).get("verdict")
        print(f"[models] report written to {out_dir} "
              f"(verdict: {verdict or 'skipped (smoke)'}, "
              f"run_valid: {report.get('run_valid')})")
        return out_dir
    finally:
        volume.commit()


@app.local_entrypoint()
def main(*args):
    """Local entrypoint: forwards CLI flags (--model krea2|ideogram,
    --smoke)."""
    argv = list(args)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if any(a == "--hf-token" or a.startswith("--hf-token=") for a in argv):
        raise SystemExit(
            "--hf-token is not accepted here; the HF token comes from the "
            "Modal secret 'huggingface'")
    model = None
    if "--model" in argv:
        j = argv.index("--model")
        if j + 1 >= len(argv):
            raise SystemExit("--model needs a value; choose from "
                             f"{sorted(MODELS)}")
        model = argv[j + 1]
        argv = argv[:j] + argv[j + 2:]
    else:
        eq = [a for a in argv if a.startswith("--model=")]
        if eq:
            model = eq[0].split("=", 1)[1]
            argv = [a for a in argv if not a.startswith("--model=")]
    if model is None:
        raise SystemExit(f"--model is required; choose from {sorted(MODELS)}")
    if model not in MODELS:
        raise SystemExit(f"unknown --model {model}; choose from {sorted(MODELS)}")
    unknown = [a for a in argv if a != "--smoke"]
    if unknown:
        raise SystemExit(f"unknown argument(s): {unknown}; only --model and "
                         "--smoke are supported")
    smoke = "--smoke" in argv
    print(f"[models] model={model} gpu=H100! timeout={HARD_TIMEOUT_SEC}s "
          f"smoke={smoke}")
    out_dir = run_models.remote(model=model, smoke=smoke)
    print(f"[models] results: {out_dir}")
