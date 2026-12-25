#!/usr/bin/env python3
"""Modal launcher for the stage-1 bench (bench/run_bench.py + bench/analyze.py).

One GPU function for the bench, GPU type from --gpu (default "H100!"), HF
token from a Modal secret, a persistent volume for HF weights and results, a
hard timeout, and pinned deps (cache-dit==1.5.1 needs
diffusers>=0.36.0 and transformers>=4.55.2; torch 2.7.1; peft for LoRA;
protobuf<6; transitive deps constrained, not over-pinned).

The bench function runs one subprocess PER ARM and commits the volume after
each arm plus in a try/finally, so a hard timeout keeps every
completed arm's results. run_bench.py resumes atomically per batch and
aborts on run_config.json mismatch ("arms" is exempt: it only selects work).

the GPU function gets memory=65536 (64 GB host RAM); arms
always run in CANONICAL order (A,B,C,D,E,F,R) regardless of the order
passed; a forwarded --hf-token is REJECTED -- the HF token comes from the
Modal secret only. the bench enables VAE slicing and needs an
80GB-class GPU (the default "H100!" is one).

Setup (once):
  modal secret create huggingface HF_TOKEN=hf_...   # FLUX.1-dev is gated
  modal volume create diffusion-cache-bench          # or let create_if_missing do it

Usage:
  modal run bench/modal_app.py -- --variant dev
  modal run bench/modal_app.py -- --variant turbo8
  modal run bench/modal_app.py -- --variant dev --smoke
  modal run bench/modal_app.py -- --variant dev --analyze
  modal run bench/modal_app.py -- --gpu A100 --variant krea
  modal run bench/modal_app.py -- --variant dev --name dev-t02 --threshold 0.2 \
      --reuse-from /cache/results/dev
  modal run bench/modal_app.py -- --variant dev --compositions-mode adversarial \
      --rank-manifest /cache/results/dev --name dev-adv
  modal run bench/modal_app.py -- --variant dev --analyze --allow-missing-arms B,R,E

--name chooses the results subdirectory under /cache/results/ (default:
<variant>[-smoke]). --compositions-mode/--rank-manifest/--reuse-from are
forwarded to run_bench.py verbatim; their paths must be VOLUME paths (e.g.
/cache/results/dev), not local paths. --allow-missing-arms is forwarded to
analyze.py. Nothing new is uploaded: the image carries the same bench files
as before (batch_check.py is a local-only diagnostic).

Results land in the volume under /cache/results/<name>/ (manifest.jsonl,
png/, run_config.json, report.json, report.md); download with:
  modal volume get diffusion-cache-bench /results/dev ./results/dev
"""

import os
import sys

import modal

# hard timeout for one GPU function; lower it with BENCH_TIMEOUT to cap spend
HARD_TIMEOUT_SEC = int(os.environ.get("BENCH_TIMEOUT", 8 * 3600))

VOLUME_NAME = "diffusion-cache-bench"
CACHE_DIR = "/cache"
RESULTS_DIR = f"{CACHE_DIR}/results"
REMOTE_BENCH_DIR = "/root/bench"

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
BENCH_FILES = [
    "bench_common.py",
    "shadow.py",
    "run_bench.py",
    "analyze.py",
    "prompts.json",
    "SPEC.md",
]

# Pinned deps. Direct dependencies are pinned exactly;
# transitive dependencies are constrained with ranges, not over-pinned.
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


def _parse_gpu(argv, default="H100!"):
    """GPU type must be known at function-decoration time, so parse it from
    sys.argv at import time (modal forwards args after `--`)."""
    if "--gpu" in argv:
        i = argv.index("--gpu")
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


GPU = _parse_gpu(sys.argv)

# .env() must come BEFORE add_local_*
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PINNED_DEPS)
    .env({"HF_HOME": f"{CACHE_DIR}/hf"})
)
for _f in BENCH_FILES:
    image = image.add_local_file(os.path.join(BENCH_DIR, _f),
                                 f"{REMOTE_BENCH_DIR}/{_f}")

app = modal.App("diffusion-cache-bench")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")  # exposes HF_TOKEN


@app.function(
    image=image,
    gpu=GPU,
    secrets=[hf_secret],
    volumes={CACHE_DIR: volume},
    timeout=HARD_TIMEOUT_SEC,
    cpu=8.0,
    memory=65536,  # 64 GB host RAM for the GPU function
)
def run_bench(variant, arms, smoke, threshold, max_warmup_steps, extra_args,
              name=None):
    """Run bench/run_bench.py on one GPU, one subprocess per arm; the volume
    is committed after every arm and in a try/finally so a hard timeout keeps
    all completed arms' results. Arms run in canonical order
    regardless of input order and a forwarded --hf-token is rejected
   . `name` chooses the results subdirectory;
    --compositions-mode/--rank-manifest/--reuse-from arrive in extra_args
    (their paths must be volume paths)."""
    import subprocess

    # bench_common is stdlib-only and uploaded next to run_bench.py
    if REMOTE_BENCH_DIR not in sys.path:
        sys.path.insert(0, REMOTE_BENCH_DIR)
    import bench_common as common

    for a in extra_args:
        if a == "--hf-token" or a.startswith("--hf-token="):
            raise ValueError(
                "--hf-token must not be forwarded to the remote runner; the "
                "HF token comes from the Modal secret 'huggingface' "
                "")
    order = {a: i for i, a in enumerate(common.ARMS)}
    arm_set = {a.strip().upper() for a in arms.split(",") if a.strip()}
    bad = arm_set - set(common.ARMS)
    if bad:
        raise ValueError(f"unknown arms: {sorted(bad)}; choose from {common.ARMS}")
    arm_list = [a for a in common.ARMS if a in arm_set]  # canonical order

    out_dir = (f"{RESULTS_DIR}/{name}" if name
               else f"{RESULTS_DIR}/{variant}" + ("-smoke" if smoke else ""))
    try:
        for arm in arm_list:
            cmd = [
                sys.executable, f"{REMOTE_BENCH_DIR}/run_bench.py",
                "--variant", variant,
                "--out", out_dir,
                "--arms", arm,
                "--threshold", str(threshold),
            ]
            if smoke:
                cmd.append("--smoke")
            if max_warmup_steps is not None:
                cmd += ["--max-warmup-steps", str(max_warmup_steps)]
            cmd += list(extra_args)
            print("[modal] running:", " ".join(cmd))
            subprocess.run(cmd, check=True)
            volume.commit()  # periodic commit: keep each finished arm
            print(f"[modal] committed volume after arm {arm}")
    finally:
        volume.commit()
    return out_dir


@app.function(
    image=image,
    secrets=[hf_secret],
    volumes={CACHE_DIR: volume},
    timeout=HARD_TIMEOUT_SEC,
    cpu=4.0,
    memory=16384,
)
def run_analyze(variant, smoke, bootstrap, seed, name=None, allow_missing=None):
    """Run bench/analyze.py on the volume results (CPU is enough). `name`
    chooses the results subdirectory; `allow_missing` is forwarded as
    --allow-missing-arms."""
    import subprocess

    results_dir = (f"{RESULTS_DIR}/{name}" if name
                   else f"{RESULTS_DIR}/{variant}" + ("-smoke" if smoke else ""))
    cmd = [
        sys.executable, f"{REMOTE_BENCH_DIR}/analyze.py",
        "--results", results_dir,
        "--bootstrap", str(bootstrap),
        "--seed", str(seed),
    ]
    if allow_missing:
        cmd += ["--allow-missing-arms", allow_missing]
    print("[modal] running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    finally:
        volume.commit()
    return os.path.join(results_dir, "report.json")


@app.local_entrypoint()
def main(*args):
    """Local entrypoint: takes *args and forwards CLI flags.
    Modal versions that pass CLI tokens as *args are supported; otherwise
    fall back to sys.argv."""
    argv = list(args) if args else sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]

    # never forward an HF token; it comes from the Modal secret.
    if any(a == "--hf-token" or a.startswith("--hf-token=") for a in argv):
        raise SystemExit(
            "--hf-token is not accepted here; the HF token comes from the "
            "Modal secret 'huggingface'")

    def flag(name, default=None):
        if name in argv:
            i = argv.index(name)
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                return argv[i + 1]
            return True
        return default

    variant = flag("--variant")
    if not variant:
        raise SystemExit("pass --variant <dev|krea|realism|turbo8|hyper8>")
    # canonical arm order regardless of input order.
    # bench_common is stdlib-only and sits next to this file.
    if BENCH_DIR not in sys.path:
        sys.path.insert(0, BENCH_DIR)
    import bench_common as common
    arms = flag("--arms", common.DEFAULT_ARMS)
    arm_set = {a.strip().upper() for a in arms.split(",") if a.strip()}
    bad = arm_set - set(common.ARMS)
    if bad:
        raise SystemExit(f"unknown arms: {sorted(bad)}; choose from {common.ARMS}")
    arms = ",".join(a for a in common.ARMS if a in arm_set)
    smoke = "--smoke" in argv
    threshold = float(flag("--threshold", "0.12"))
    max_warmup = flag("--max-warmup-steps")
    max_warmup = int(max_warmup) if max_warmup else None
    bootstrap = int(flag("--bootstrap", "2000"))
    seed = int(flag("--seed", "0"))
    analyze = "--analyze" in argv
    # --name chooses the results subdirectory
    name = flag("--name")
    if not isinstance(name, str):
        name = None
    # --allow-missing-arms goes to analyze.py only
    allow_missing = flag("--allow-missing-arms")
    if not isinstance(allow_missing, str):
        allow_missing = None

    # everything unrecognized is forwarded to run_bench.py verbatim
    # (--compositions-mode/--rank-manifest/--reuse-from included; their paths
    # must be volume paths)
    known = {"--variant", "--arms", "--smoke", "--threshold",
             "--max-warmup-steps", "--bootstrap", "--seed", "--analyze", "--gpu",
             "--name", "--allow-missing-arms"}
    extra = []
    skip_next = False
    for i, a in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if a in known:
            if a in ("--variant", "--arms", "--threshold", "--max-warmup-steps",
                     "--bootstrap", "--seed", "--gpu", "--name",
                     "--allow-missing-arms"):
                skip_next = True
            continue
        extra.append(a)

    print(f"[modal] gpu={GPU} variant={variant} arms={arms} smoke={smoke}"
          + (f" name={name}" if name else ""))
    out_dir = run_bench.remote(variant, arms, smoke, threshold, max_warmup,
                               extra, name)
    print(f"[modal] bench results: {out_dir}")
    if analyze:
        report = run_analyze.remote(variant, smoke, bootstrap, seed, name,
                                    allow_missing)
        print(f"[modal] report: {report}")
