"""Pure (stdlib-only) helpers shared by the stage-1 bench runner, analysis and tests.

Nothing in this module imports torch / diffusers / cache_dit so it can be unit-tested
on CPU and imported anywhere. GPU-side code lives in run_bench.py.

(cache-dit API references verified against .ref/cache_dit, cache-dit 1.5.1:
  - DBCacheConfig defaults: caching/cache_contexts/cache_config.py
  - steps_mask(compute_bins, cache_bins, total_steps): caching/cache_interface.py
    (explicit bins do NOT force the last step; only predefined policies do)
  - warmup truncation with a steps mask: CachedContext.warmup_steps in
    caching/cache_contexts/cache_context.py truncates max_warmup_steps to the
    mask's leading run of 1s, so a static mask reproduces a dynamic run's
    warmup/compute/cache decisions exactly (see run_bench.py module docstring)
)
"""

import hashlib
import json
import math
import os
import random
from collections import defaultdict

# ---------------------------------------------------------------------------
# Variants (SPEC.md "Models"). Revisions are resolved at runner start and
# recorded in the manifest; override with --model-revision / --lora-revision.
# LoRA weight names are the real filenames in each repo:
#   XLabs-AI/flux-RealismLora        -> lora.safetensors
#   alimama-creative/FLUX.1-Turbo-Alpha -> diffusion_pytorch_model.safetensors
#   ByteDance/Hyper-SD               -> Hyper-FLUX.1-dev-8steps-lora.safetensors
# "warmup" is the per-variant default max_warmup_steps: 8-step variants default
# to 2; None means the cache-dit library default (8), read from
# the installed library at runtime.
# ---------------------------------------------------------------------------

VARIANTS = {
    "dev": {
        "model": "black-forest-labs/FLUX.1-dev",
        "steps": 28,
        "guidance": 3.5,
        "warmup": None,
        "lora": None,
    },
    "krea": {
        "model": "black-forest-labs/FLUX.1-Krea-dev",
        "steps": 28,
        "guidance": 4.5,
        "warmup": None,
        "lora": None,
    },
    "realism": {
        "model": "black-forest-labs/FLUX.1-dev",
        "steps": 28,
        "guidance": 3.5,
        "warmup": None,
        "lora": {
            "repo": "XLabs-AI/flux-RealismLora",
            "weight_name": "lora.safetensors",
            "scale": 1.0,
        },
    },
    "turbo8": {
        "model": "black-forest-labs/FLUX.1-dev",
        "steps": 8,
        "guidance": 3.5,
        "warmup": 2,
        "lora": {
            "repo": "alimama-creative/FLUX.1-Turbo-Alpha",
            "weight_name": "diffusion_pytorch_model.safetensors",
            "scale": 1.0,
        },
    },
    "hyper8": {
        "model": "black-forest-labs/FLUX.1-dev",
        "steps": 8,
        "guidance": 3.5,
        "warmup": 2,
        "lora": {
            "repo": "ByteDance/Hyper-SD",
            "weight_name": "Hyper-FLUX.1-dev-8steps-lora.safetensors",
            "scale": 0.125,
        },
    },
}

DEFAULT_THRESHOLD = 0.12  # residual_diff_threshold (flag --threshold)
DEFAULT_BATCH_SIZE = 4
DEFAULT_COMPOSITIONS = 3
DEFAULT_COMPOSITION_SEED = 20240601
DEFAULT_SEEDS = [0, 1]
DEFAULT_HEIGHT = 1024
DEFAULT_WIDTH = 1024

# Library default for DBCacheConfig.max_warmup_steps in cache-dit 1.5.1 is 8
# (caching/cache_contexts/cache_config.py). The runner reads the true default
# from the installed library at runtime when neither --max-warmup-steps nor a
# variant default applies; this constant is only a documented fallback.
LIBRARY_DEFAULT_MAX_WARMUP_STEPS = 8

# --smoke preset: 2 prompts, 1 seed, a 4-step-safe config, 512px.
# warmup is lowered to 1 so cache decisions can actually trigger within 4 steps
# (the library default of 8 would warm up through every step).
SMOKE = {
    "num_prompts": 2,
    "seeds": [0],
    "steps": 4,
    "height": 512,
    "width": 512,
    "batch_size": 2,
    "max_warmup_steps": 1,
}

# Canonical arm order. F and R depend on D and C results respectively, so they
# sort after them; E depends on C.
ARMS = ("A", "B", "C", "D", "E", "F", "R")
DEFAULT_ARMS = ",".join(ARMS)


# ---------------------------------------------------------------------------
# Prompts / samples
# ---------------------------------------------------------------------------

def load_prompts(path):
    """Load and validate bench/prompts.json.

    Returns a list of {"id", "category", "prompt"} dicts. Raises ValueError on
    duplicate ids, empty prompts or a wrong entry count.
    """
    with open(path, "r", encoding="utf-8") as f:
        prompts = json.load(f)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    ids = set()
    for entry in prompts:
        for key in ("id", "category", "prompt"):
            if key not in entry or not str(entry[key]).strip():
                raise ValueError(f"{path}: entry missing non-empty '{key}': {entry!r}")
        if entry["id"] in ids:
            raise ValueError(f"{path}: duplicate prompt id {entry['id']!r}")
        ids.add(entry["id"])
    return prompts


def prompts_hash(path):
    """sha256 of the prompts file bytes; recorded in run_config.json so a
    resumed run aborts if the prompt set changed."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def file_sha256(path):
    """sha256 of any file's bytes; used for provenance recording
    (--reuse-from rows, --rank-manifest in run_config.json)."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sample_id(prompt_id, seed):
    return f"{prompt_id}-s{seed}"


def latent_seed(seed, prompt_index):
    """Unique initial-noise seed per sample: seed*1000 + prompt index
   . Identical across all arms because latents are generated
    once per sample on CPU and reused everywhere."""
    return int(seed) * 1000 + int(prompt_index)


def build_samples(prompts, seeds):
    """Expand prompts x seeds into the sample list (canonical order).

    Each sample carries its prompt_index (position in the prompts list), which
    together with the seed determines the initial-noise latent seed.
    """
    samples = []
    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            samples.append({
                "sample_id": sample_id(prompt["id"], seed),
                "prompt_id": prompt["id"],
                "prompt_index": prompt_index,
                "category": prompt["category"],
                "prompt": prompt["prompt"],
                "seed": int(seed),
                "latent_seed": latent_seed(seed, prompt_index),
            })
    return samples


# ---------------------------------------------------------------------------
# Peer compositions (arms B/D/E): seeded permutations of the prompts WITHIN
# each seed group, interleaved round-robin across seeds and chunked into
# batches. No batch may contain the same prompt twice: a batch
# never mixes two seeds of one prompt. Compositions that violate the rule are
# reshuffled (same RNG) until valid.
# ---------------------------------------------------------------------------

def make_compositions(samples, n_compositions=DEFAULT_COMPOSITIONS,
                      batch_size=DEFAULT_BATCH_SIZE, seed=DEFAULT_COMPOSITION_SEED,
                      max_attempts=10000):
    """Return `n_compositions` distinct seeded compositions of `samples`.

    `samples` is a list of dicts with "sample_id", "prompt_id" and "seed".
    Each composition is a list of batches; each batch is a list of sample_ids.
    Every sample appears exactly once per composition, and no batch contains
    the same prompt_id twice.

    Deterministic for a given seed. Distinctness across compositions is
    guaranteed by construction while distinct valid permutations exist; when
    they are exhausted (tiny smoke configs) the search degrades gracefully
    and may repeat a composition. Raises ValueError when no prompt-valid
    composition exists at all (e.g. batch_size larger than the prompt count).
    """
    if n_compositions < 1:
        raise ValueError("n_compositions must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not samples:
        raise ValueError("samples must be non-empty")

    by_seed = {}
    for s in samples:
        by_seed.setdefault(int(s["seed"]), []).append(s)
    seed_groups = [by_seed[k] for k in sorted(by_seed)]
    prompt_of = {s["sample_id"]: s["prompt_id"] for s in samples}

    rng = random.Random(seed)
    compositions = []
    seen = set()
    attempts = 0
    while len(compositions) < n_compositions:
        attempts += 1
        if attempts > max_attempts:
            if compositions:
                # Distinct valid permutations exhausted (tiny configs):
                # degrade gracefully and repeat the last valid one.
                compositions.append(compositions[-1])
                continue
            raise ValueError(
                "could not build a composition where no batch contains the "
                "same prompt twice; reduce --batch-size or add prompts")
        groups = []
        for group in seed_groups:
            g = list(group)
            rng.shuffle(g)
            groups.append(g)
        # round-robin interleave across seed groups
        order = []
        for i in range(max(len(g) for g in groups)):
            for g in groups:
                if i < len(g):
                    order.append(g[i]["sample_id"])
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if any(len({prompt_of[sid] for sid in b}) != len(b) for b in batches):
            continue  # duplicate prompt inside a batch: reshuffle
        key = tuple(sid for b in batches for sid in b)
        if key in seen:
            continue  # duplicate of an earlier composition: reshuffle
        seen.add(key)
        compositions.append(batches)
    return compositions


# ---------------------------------------------------------------------------
# Adversarial peer compositions (SPEC.md, --compositions-mode adversarial)
# ---------------------------------------------------------------------------

def mean_shadow_diffs(lines, variant=None, arm="D"):
    """Mean per-row shadow diff per sample, from an earlier manifest's arm D
    shadow records (the --rank-manifest ranking source).

    Each shadow entry records "diff_i" (the per-row residual diff logged next
    to the batch decision); non-finite diffs (recorded as None) are skipped.
    Returns {sample_id: mean diff}; samples with no finite shadow diff are
    ABSENT from the map -- callers treat that as a missing rank and error.
    `variant` filters rows to one variant when the manifest holds several.
    """
    values = defaultdict(list)
    for line in lines:
        if line.get("arm") != arm:
            continue
        if variant is not None and line.get("variant") != variant:
            continue
        sid = line.get("sample_id")
        for entry in (line.get("shadow") or []):
            d = entry.get("diff_i")
            if d is None:
                continue
            try:
                d = float(d)
            except (TypeError, ValueError):
                continue
            if math.isfinite(d):
                values[sid].append(d)
    return {sid: sum(v) / len(v) for sid, v in values.items() if v}


def adversarial_compositions(samples, ranks,
                             n_compositions=DEFAULT_COMPOSITIONS,
                             batch_size=DEFAULT_BATCH_SIZE):
    """Adversarial peer compositions: rank samples by mean
    shadow diff (highest change first); every batch pairs ONE highest-change
    sample with (batch_size - 1) lowest-change ones, so the shared batch
    decision is stress-tested against the samples that changed most.

    - `ranks` maps sample_id -> mean shadow diff; a sample with no rank is an
      error (never silently unranked).
    - Deterministic: ranking ties break by sample_id; the per-composition
      rotations are fixed functions of the composition index, and the peer
      assignment is a fixed-order max flow (see _deal_adversarial_lows).
    - Every composition is a full partition of `samples` and no batch
      contains the same prompt_id twice (the same invariant as
      make_compositions). The peer assignment is solved exactly, so a valid
      partition is found whenever one exists; ValueError is raised only when
      none exists (e.g. batch_size larger than the prompt count).

    Returns the same structure as make_compositions: a list of compositions,
    each a list of batches, each batch a list of sample_ids.
    """
    if n_compositions < 1:
        raise ValueError("n_compositions must be >= 1")
    if batch_size < 2:
        raise ValueError("adversarial compositions need batch_size >= 2 "
                         "(1 highest-change sample + lowest-change peers)")
    if not samples:
        raise ValueError("samples must be non-empty")
    missing = sorted(s["sample_id"] for s in samples
                     if s["sample_id"] not in ranks)
    if missing:
        raise ValueError(
            "adversarial mode needs a mean shadow diff rank for every "
            f"sample; missing ranks for: {missing}")
    prompt_of = {s["sample_id"]: s["prompt_id"] for s in samples}
    all_ids = sorted(s["sample_id"] for s in samples)
    # highest change first; ties broken by sample_id (deterministic)
    ranked = sorted((s["sample_id"] for s in samples),
                    key=lambda sid: (-float(ranks[sid]), sid))
    n = len(ranked)
    n_batches = -(-n // batch_size)  # ceil
    highs = ranked[:n_batches]   # one highest-change sample per batch
    lows = ranked[n_batches:]    # the lowest-change ones
    # Low capacity per batch: every batch fills up to batch_size except the
    # last, which takes the remainder (the same batch shapes
    # make_compositions produces); the capacities sum to len(lows) exactly.
    caps = [batch_size - 1] * n_batches
    caps[-1] = len(lows) - (n_batches - 1) * (batch_size - 1)
    compositions = []
    for c in range(n_compositions):
        h = highs[c % n_batches:] + highs[:c % n_batches]
        shift = (c * (batch_size - 1)) % len(lows) if lows else 0
        l = lows[shift:] + lows[:shift]
        # batch trial order rotates per composition (deterministic)
        ro = c % n_batches
        order = list(range(n_batches))
        order = order[ro:] + order[:ro]
        batches = _deal_adversarial_lows(h, l, order, caps, prompt_of)
        flat = [sid for b in batches for sid in b]
        if sorted(flat) != all_ids:
            raise ValueError("internal error: adversarial composition is not "
                             "a partition of the samples")
        for b in batches:
            if len({prompt_of[x] for x in b}) != len(b):
                raise ValueError("internal error: duplicate prompt in an "
                                 "adversarial batch")
        compositions.append(batches)
    return compositions


def _deal_adversarial_lows(highs, lows, batch_order, caps, prompt_of):
    """Deal `lows` into the batches anchored by `highs` (one high per batch).

    No batch may contain the same prompt twice, so a low copy of prompt P can
    only join a batch whose high and other lows do not carry P. Greedy
    dealing tries batches in a fixed order and can paint itself into a corner
    (a sample becomes unplaceable although a valid partition exists), so the
    assignment is solved EXACTLY as a deterministic max flow over the
    bipartite graph prompt -> batch:

      - source -> prompt P, capacity = number of low copies of P,
      - prompt P -> batch j, capacity 1, only when batch j's high does not
        carry P (capacity 1 also forbids two lows of P in one batch),
      - batch j -> sink, capacity = caps[j].

    A full flow exists exactly when a valid partition exists. The augmenting
    path search walks every adjacency list in a fixed insertion order
    (prompts by first appearance in `lows`, batches in `batch_order`), so the
    result is deterministic. Raises ValueError when no valid assignment
    exists. Returns the batches: [high] + lows ordered by their position in
    `lows`.
    """
    n_batches = len(highs)
    if not lows:
        return [[hid] for hid in highs]
    # low copies grouped by prompt, in `lows` order (deterministic)
    copies = {}
    prompt_order = []
    for sid in lows:
        p = prompt_of[sid]
        if p not in copies:
            copies[p] = []
            prompt_order.append(p)
        copies[p].append(sid)
    # residual graph; nodes are tagged tuples so a prompt id can never
    # collide with a batch index
    SRC, SNK = ("source",), ("sink",)
    graph = {}

    def add_edge(u, v, cap):
        graph.setdefault(u, {})
        graph.setdefault(v, {})
        graph[u][v] = graph[u].get(v, 0) + cap
        graph[v].setdefault(u, 0)

    for p in prompt_order:
        add_edge(SRC, ("prompt", p), len(copies[p]))
        for j in batch_order:
            if prompt_of[highs[j]] != p:
                add_edge(("prompt", p), ("batch", j), 1)
    for j in range(n_batches):
        if caps[j] > 0:
            add_edge(("batch", j), SNK, caps[j])

    def augment(u, visited, path):
        """First augmenting path from u to SNK; adjacency in insertion order."""
        if u is SNK:
            return path
        for v, cap in graph[u].items():
            if cap > 0 and v not in visited:
                visited.add(v)
                found = augment(v, visited, path + [(u, v)])
                if found is not None:
                    return found
        return None

    flow = 0
    total = len(lows)
    while flow < total:
        path = augment(SRC, {SRC}, [])
        if path is None:
            break
        bottleneck = min(graph[u][v] for u, v in path)
        for u, v in path:
            graph[u][v] -= bottleneck
            graph[v][u] += bottleneck
        flow += bottleneck
    if flow < total:
        raise ValueError(
            "could not build an adversarial composition without repeating a "
            "prompt inside a batch: no valid assignment of the lowest-change "
            "peers to the highest-change anchors exists. Reduce --batch-size "
            "or add prompts.")
    # net flow on a prompt -> batch edge = 1 - residual (original capacity 1)
    assignment = {j: [] for j in range(n_batches)}
    for p in prompt_order:
        reached = [j for j in batch_order
                   if graph[("prompt", p)].get(("batch", j), 1) == 0]
        for sid, j in zip(copies[p], reached):
            assignment[j].append(sid)
    pos = {sid: i for i, sid in enumerate(lows)}
    return [[highs[j]] + sorted(assignment[j], key=pos.__getitem__)
            for j in range(n_batches)]


# ---------------------------------------------------------------------------
# Static step masks (arms E, F, R)
# ---------------------------------------------------------------------------

def static_mask(total_steps, num_compute, warmup):
    """Build a static compute mask of length `total_steps` with exactly
    `num_compute` computed steps (1s), where:

      - the first `forced = max(warmup, 1)` steps are always 1: DBCache forces
        compute during warmup, and step 0 always computes (no previous residual
        buffer exists), so counting them as mask-1 keeps the computed-step
        count exact. With a mask present, cache-dit truncates warmup to the
        mask's leading run of 1s (CachedContext.warmup_steps), which keeps a
        mask-driven call consistent with the dynamic run it replays,
      - the remaining computes are placed at the MIDPOINTS of `remaining`
        equal segments of [forced, total_steps): this spreads
        them evenly and means the final step is NOT ALWAYS computed
        (endpoint-inclusive spacing used to put a compute on the last step
        whenever the count allowed),
      - a static mask may cache the final step, exactly like a dynamic run
        can,
      - num_compute == forced is allowed (warmup-only compute).

    Raises ValueError when num_compute < forced (an exact count match is
    impossible) or when warmup >= total_steps (the runner rejects this before
    model load; see SPEC.md).
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if not 0 <= warmup < total_steps:
        raise ValueError(f"warmup must be in [0, {total_steps - 1}], got {warmup}")
    forced = max(warmup, 1)  # step 0 always computes (no previous buffer)
    if not forced <= num_compute <= total_steps:
        raise ValueError(
            f"num_compute must be in [{forced}, {total_steps}] (forced compute "
            f"prefix = max(warmup, 1) = {forced}), got {num_compute}. Lower "
            f"--max-warmup-steps or use a variant with more steps.")

    mask = [0] * total_steps
    for i in range(forced):
        mask[i] = 1
    remaining = num_compute - forced
    if remaining == 0:
        return mask

    # Midpoint of segment i of `remaining` equal segments spanning
    # [forced, total_steps): forced + floor((2i + 1) * span / (2 * remaining)).
    # remaining <= span is guaranteed (num_compute <= total_steps), so the
    # positions are strictly increasing (no duplicates) and every position
    # lies in [forced, total_steps).
    span = total_steps - forced
    for i in range(remaining):
        mask[forced + ((2 * i + 1) * span) // (2 * remaining)] = 1
    return mask


def e_mask_from_c_rows(c_lines, sample_ids, steps, warmup):
    """Static mask for arm E, derived from the CURRENT arm C rows (SPEC.md
    #1, #3): the computed-step count is matched to the rounded mean of the C
    rows' steps_computed.

    `c_lines` are the arm C manifest rows of one variant; `sample_ids` is the
    full expected sample list. The C rows must cover EXACTLY the expected
    samples -- one row each, none missing, none extra, no duplicates -- else
    ValueError (arm E's mask is only meaningful against the complete C
    schedule). Also raises ValueError when a row lacks steps_computed or when
    static_mask rejects the resulting count."""
    expected = set(sample_ids)
    by_sid = {}
    for line in c_lines:
        sid = line.get("sample_id")
        if sid in by_sid:
            raise ValueError(f"duplicate arm C row for sample {sid!r}")
        by_sid[sid] = line
    missing = [sid for sid in sample_ids if sid not in by_sid]
    extra = sorted(sid for sid in by_sid if sid not in expected)
    if missing or extra:
        raise ValueError(
            f"arm E needs exactly all C samples: missing={missing} extra={extra}")
    values = []
    for sid in sample_ids:
        v = by_sid[sid].get("steps_computed")
        if v is None:
            raise ValueError(f"arm C row for sample {sid!r} has no steps_computed")
        values.append(int(v))
    k = int(round(sum(values) / len(values)))
    return static_mask(steps, k, warmup)


def mask_from_skipped(total_steps, skipped):
    """Static compute mask replaying a recorded dynamic skip pattern:
    0 at every skipped step, 1 elsewhere (arms F and R, SPEC.md).

    Step 0 can never be skipped in a dynamic DBCache run (warmup or the empty
    residual buffer forces compute), so a pattern skipping step 0 is rejected:
    cache-dit's static path would apply a cache buffer that does not exist yet.
    """
    skipped = sorted(int(s) for s in skipped)
    if len(set(skipped)) != len(skipped):
        raise ValueError(f"duplicate skipped steps: {skipped}")
    if any(s < 0 or s >= total_steps for s in skipped):
        raise ValueError(f"skipped steps out of range [0, {total_steps}): {skipped}")
    if skipped and skipped[0] == 0:
        raise ValueError("step 0 can never be skipped in a dynamic run; "
                         "refusing to build a mask that caches it")
    mask = [1] * total_steps
    for s in skipped:
        mask[s] = 0
    return mask


def skipped_from_mask(mask):
    """The step indices a mask marks as cached (0s). A mask-driven call must
    assert its actual skipped steps equal this list."""
    return [i for i, m in enumerate(mask) if m == 0]


def mask_to_bins(mask):
    """Run-length encode a mask (which must start with 1) into
    (compute_bins, cache_bins) compatible with cache_dit.steps_mask.

    len(compute_bins) == len(cache_bins) or len(cache_bins) + 1.
    """
    if not mask or mask[0] != 1:
        raise ValueError("mask must start with a compute step (1)")
    compute_bins, cache_bins = [], []
    current, run = mask[0], 1
    for m in mask[1:]:
        if m == current:
            run += 1
        else:
            (compute_bins if current == 1 else cache_bins).append(run)
            current, run = m, 1
    (compute_bins if current == 1 else cache_bins).append(run)
    if not (len(compute_bins) == len(cache_bins)
            or len(compute_bins) == len(cache_bins) + 1):
        raise ValueError(f"mask does not alternate compute/cache runs: {mask}")
    return compute_bins, cache_bins


def steps_mask_from_bins(compute_bins, cache_bins, total_steps):
    """Local mirror of cache_dit.caching.cache_interface._steps_mask.

    Used by the CPU tests to verify mask_to_bins round-trips against the
    library. 1 = compute, 0 = cache. Note the library does NOT force the last
    step to compute on this explicit-bins path.
    """
    mask = []
    step = 0
    compute_bins = list(compute_bins)
    cache_bins = list(cache_bins)
    compute_bins.reverse()  # use as stacks
    cache_bins.reverse()
    if total_steps is not None:
        assert sum(compute_bins) + sum(cache_bins) >= total_steps, (
            "The sum of compute and cache intervals must be at least total_steps.")
    else:
        total_steps = sum(compute_bins) + sum(cache_bins)
    while step < total_steps:
        if compute_bins:
            ci = compute_bins.pop()
            mask.extend([1] * ci)
            step += ci
        if cache_bins:
            cai = cache_bins.pop()
            mask.extend([0] * cai)
            step += cai
        if step >= total_steps:
            break
    return mask[:total_steps]


# ---------------------------------------------------------------------------
# run_config.json: record the full configuration of a results
# dir and abort a resume on any mismatch, so results from incompatible configs
# never mix. "arms" is exempt from comparison: it only selects which arms to
# run and never alters any result. The HF token is never stored.
# ---------------------------------------------------------------------------

RUN_CONFIG_EXEMPT_KEYS = ("arms",)


def build_run_config(*, variant, smoke, threshold, warmup, batch_size,
                     compositions, composition_seed, seeds, steps, guidance,
                     height, width, device, model_revision, lora, versions,
                     gpu_name, prompts_sha256, arms, reset_every_call,
                     compositions_mode="random", rank_manifest=None,
                     rank_diffs=None):
    """The canonical run configuration recorded in run_config.json.

    compositions_mode / rank_manifest / rank_diffs record the boundary-run
    composition settings: "random" seeded permutations, or
    "adversarial" batches built from the mean shadow diffs of an earlier
    manifest (rank_manifest = {"path", "sha256"} or None, rank_diffs =
    {sample_id: mean diff} or None)."""
    return {
        "variant": variant,
        "smoke": bool(smoke),
        "threshold": float(threshold),
        "max_warmup_steps": int(warmup),
        "batch_size": int(batch_size),
        "compositions": int(compositions),
        "composition_seed": int(composition_seed),
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "guidance": float(guidance),
        "height": int(height),
        "width": int(width),
        "device": device,
        "revisions": {
            "model": model_revision,
            "lora": lora,
        },
        "versions": versions,
        "gpu_name": gpu_name,
        "prompts_sha256": prompts_sha256,
        "arms": list(arms),  # informational only; exempt from comparison
        # whether cache state is reset before every call affects
        # results, so it is part of the compared configuration.
        "reset_every_call": bool(reset_every_call),
        # boundary-run composition settings (recorded so a
        # resume aborts on any change and the ranking is auditable).
        "compositions_mode": str(compositions_mode),
        "rank_manifest": rank_manifest,
        "rank_diffs": rank_diffs,
    }


def compare_run_config(stored, current):
    """Return a list of human-readable mismatch strings between a stored
    run_config.json and the current configuration. Empty list means compatible.
    Keys in RUN_CONFIG_EXEMPT_KEYS are skipped."""
    mismatches = []
    for key in sorted(set(stored) | set(current)):
        if key in RUN_CONFIG_EXEMPT_KEYS:
            continue
        if stored.get(key) != current.get(key):
            mismatches.append(
                f"{key}: stored={stored.get(key)!r} != current={current.get(key)!r}")
    return mismatches


# ---------------------------------------------------------------------------
# --reuse-from: copy arm A (and B when present) rows + PNGs
# from an earlier run, but ONLY when every result-affecting field matches.
# Threshold / warmup / composition settings may differ (they do not affect
# the uncached arms A and B); anything else that could change A/B outputs
# must match, otherwise the copy is refused with an error.
# ---------------------------------------------------------------------------

REUSE_MATCH_KEYS = ("revisions", "versions", "steps", "guidance", "height",
                    "width", "seeds", "prompts_sha256", "gpu_name",
                    "batch_size", "smoke")


def reuse_compatibility_errors(src_config, dst_config):
    """Error strings when an earlier run's config (src) may not be reused for
    the current run (dst) under --reuse-from. Empty list means compatible."""
    errors = []
    for key in REUSE_MATCH_KEYS:
        if src_config.get(key) != dst_config.get(key):
            errors.append(f"{key}: source={src_config.get(key)!r} != "
                          f"current={dst_config.get(key)!r}")
    return errors


def select_reuse_rows(src_lines, dst_lines, variant, expected_sample_ids,
                      src_png_exists):
    """Choose the earlier run's rows to copy under --reuse-from: arm A rows,
    and arm B rows when the earlier run has them, for this variant, whose
    source PNG exists and which are not already in the target manifest.

    Returns (rows, skipped): rows are the source line dicts to copy (the
    caller adds provenance and copies the PNGs); skipped is a list of
    (line, reason) for everything left out."""
    dst_keys = {(l.get("arm"), l.get("composition"), l.get("sample_id"))
                for l in dst_lines}
    expected = set(expected_sample_ids)
    rows, skipped = [], []
    for line in src_lines:
        if line.get("variant") != variant:
            continue
        arm = line.get("arm")
        if arm not in ("A", "B"):
            continue
        sid = line.get("sample_id")
        key = (arm, line.get("composition"), sid)
        if key in dst_keys:
            skipped.append((line, "already present in the target manifest"))
            continue
        if sid not in expected:
            skipped.append((line, "sample not in the current prompts x seeds "
                                  "matrix"))
            continue
        image = line.get("image")
        if not image or not src_png_exists(image):
            skipped.append((line, "source PNG missing"))
            continue
        rows.append(line)
    return rows, skipped


# ---------------------------------------------------------------------------
# Atomic-batch resume planning
# ---------------------------------------------------------------------------

def batch_key(line):
    """Identity of the batch a manifest line belongs to."""
    return (line.get("arm"), line.get("composition"), line.get("batch_index"))


def plan_batches(expected_batches, lines, png_exists, extra_pending_keys=None):
    """Plan an atomic-batch resume.

    `expected_batches` is an iterable of dicts {"arm", "composition",
    "batch_index", "sample_ids"} covering every arm that may have lines in the
    manifest (the runner passes all arms, not just the requested ones, so
    lines of arms that are not being run now are never dropped); `lines` are
    existing manifest lines; `png_exists` maps a line's "image" path to bool.
    `extra_pending_keys` optionally forces the given (arm, composition,
    batch_index) batches to be treated as pending (their lines stale) -- used
    for derived arms (E/F/R) whose recorded source no longer matches the
    current source rows (SPEC.md, see derived_stale_batch_keys).

    A batch is COMPLETE iff every expected sample_id has exactly one manifest
    line with the batch's key and an existing PNG. Returns a dict:
      "complete": expected batches that are done,
      "pending":  expected batches that must be (re-)run in full,
      "stale":    existing lines to drop before re-running (all lines of
                  incomplete batches, duplicate rows, rows with an unexpected
                  sample_id, and lines whose batch key is not expected at all).
    Re-running a pending batch rewrites all of its rows, so no duplicate rows
    can survive a resume.
    """
    extra_pending_keys = set(extra_pending_keys or ())
    by_key_sid = {}
    for line in lines:
        by_key_sid.setdefault((batch_key(line), line.get("sample_id")), []).append(line)

    expected_keys = set()
    expected_sids = {}
    complete, pending = [], []
    for batch in expected_batches:
        key = (batch["arm"], batch["composition"], batch["batch_index"])
        expected_keys.add(key)
        expected_sids[key] = set(batch["sample_ids"])
        ok = key not in extra_pending_keys
        for sid in batch["sample_ids"]:
            rows = by_key_sid.get((key, sid), [])
            if len(rows) != 1:
                ok = False
                break
            image = rows[0].get("image")
            if not image or not png_exists(image):
                ok = False
                break
        (complete if ok else pending).append(batch)

    pending_keys = {(b["arm"], b["composition"], b["batch_index"]) for b in pending}
    stale = []
    for line in lines:
        key = batch_key(line)
        if (key not in expected_keys or key in pending_keys
                or line.get("sample_id") not in expected_sids.get(key, ())):
            stale.append(line)
    return {"complete": complete, "pending": pending, "stale": stale}


# ---------------------------------------------------------------------------
# Derived-arm staleness
# ---------------------------------------------------------------------------

def derived_stale_batch_keys(lines, expected_batches, sample_ids, steps,
                             warmup, pending_keys):
    """Batch keys of derived-arm rows (E, F, R) whose recorded source no
    longer matches the CURRENT source rows, so a resume regenerates them
    instead of trusting a stale schedule.

    - F row: source is the D row for the same sample and composition. Stale
      when the D row is missing, the D batch is pending (it will be
      regenerated), the recorded source_skipped_steps differ from the D row's
      current skipped_steps, or the recorded steps_mask is not the mask built
      from the current D skipped steps.
    - R row: the same against the C row (composition None).
    - E row: source is the whole C schedule. Stale when the C rows do not
      cover exactly the expected samples, any C batch is
      pending, or the mask recomputed from the current C rows differs from
      the recorded steps_mask.

    `lines` are the manifest rows of ONE variant; `pending_keys` are the
    (arm, composition, batch_index) keys the base resume plan will re-run.
    Returns a set of batch keys to force pending via plan_batches'
    extra_pending_keys.
    """
    pending_keys = set(pending_keys or ())
    row_of = {}
    for line in lines:
        row_of[(line.get("arm"), line.get("composition"),
                line.get("sample_id"))] = line
    batch_key_of = {}
    for batch in expected_batches:
        key = (batch["arm"], batch["composition"], batch["batch_index"])
        for sid in batch["sample_ids"]:
            batch_key_of[(batch["arm"], batch["composition"], sid)] = key

    stale = set()

    def force(arm, composition, sid):
        key = batch_key_of.get((arm, composition, sid))
        if key is not None:
            stale.add(key)

    # F and R: per-row source comparison.
    for line in lines:
        arm = line.get("arm")
        if arm not in ("F", "R"):
            continue
        sid = line.get("sample_id")
        comp = line.get("composition")
        src_arm = "D" if arm == "F" else "C"
        src_comp = comp if arm == "F" else None
        src = row_of.get((src_arm, src_comp, sid))
        src_key = batch_key_of.get((src_arm, src_comp, sid))
        if src is None or src_key in pending_keys:
            force(arm, comp, sid)
            continue
        current = sorted(int(s) for s in (src.get("skipped_steps") or []))
        recorded = line.get("source_skipped_steps")
        if recorded is None or sorted(int(s) for s in recorded) != current:
            force(arm, comp, sid)
            continue
        try:
            want_mask = mask_from_skipped(steps, current)
        except ValueError:
            force(arm, comp, sid)
            continue
        if line.get("steps_mask") != want_mask:
            force(arm, comp, sid)

    # E: one shared mask derived from ALL C rows.
    e_keys = {key for key in batch_key_of.values() if key[0] == "E"}
    c_lines = [l for l in lines if l.get("arm") == "C"]
    c_pending = any(
        batch_key_of.get(("C", None, l.get("sample_id"))) in pending_keys
        for l in c_lines)
    try:
        mask = e_mask_from_c_rows(c_lines, sample_ids, steps, warmup)
    except ValueError:
        mask = None
    if mask is None or c_pending:
        stale.update(e_keys)
    else:
        for line in lines:
            if line.get("arm") == "E" and line.get("steps_mask") != mask:
                force("E", line.get("composition"), line.get("sample_id"))
    return stale


# ---------------------------------------------------------------------------
# Manifest IO: rewrites are atomic (temp file + os.replace);
# loading tolerates (drops) only a FINAL record that is incomplete (a crash
# mid-write) AND has no trailing newline -- a newline-terminated malformed
# record was fully written and is corruption, so it raises, as does any
# other malformed line.
# ---------------------------------------------------------------------------

def _truncation_consistent(line, err):
    """True when a JSONDecodeError is consistent with a write cut short
    mid-record (a crash mid-write) rather than a complete but malformed
    record: an unterminated string, or a parse error reported at the very
    end of the line (the parser ran out of input mid-record)."""
    if err.msg.startswith("Unterminated string"):
        return True
    return err.pos >= len(line.rstrip())


def load_manifest(path):
    """Load a JSONL manifest. Returns (lines, dropped_tail): dropped_tail is
    True when the final record was incomplete (a crash mid-write) and dropped.

    Only a FINAL record that is incomplete AND has no trailing newline is
    tolerated: a crash mid-write leaves a partial line with no newline,
    while a newline-terminated malformed record was fully written and
    raises (as does any other malformed line). A missing file returns
    ([], False)."""
    if not os.path.exists(path):
        return [], False
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    terminated = content.endswith("\n")
    raw = content.splitlines()
    last = max((i for i, line in enumerate(raw) if line.strip()), default=-1)
    lines = []
    dropped = False
    for i, line in enumerate(raw):
        if not line.strip():
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError as e:
            if i == last and not terminated and _truncation_consistent(line, e):
                dropped = True  # incomplete final record: tolerate and drop
                continue
            raise ValueError(
                f"{path}: malformed manifest line {i + 1} (only an incomplete "
                f"final record without a trailing newline may be dropped): "
                f"{e}: {line!r}")
    return lines, dropped


def write_manifest(path, lines):
    """Atomically rewrite a JSONL manifest: write a temp file in the same
    directory, fsync it, then os.replace it over the target, so a crash
    mid-write never leaves a half-written manifest behind."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def manifest_has_content(path):
    """True when the manifest file exists and holds any non-whitespace
    content (a complete record or a truncated tail)."""
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        return any(line.strip() for line in f)


def resume_config_error(manifest_path, rc_path):
    """Error string when a resume would build on results of unknown
    configuration: manifest.jsonl is non-empty but run_config.json is
    missing. Returns None when the resume preconditions hold (a fresh or
    empty output dir, or a run_config.json is present)."""
    if os.path.exists(rc_path) or not manifest_has_content(manifest_path):
        return None
    return (
        f"{manifest_path} is non-empty but {rc_path} is missing; refusing "
        f"to resume or overwrite results whose configuration is unknown. "
        f"Restore run_config.json or use a fresh --out directory.")


def prompts_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")
