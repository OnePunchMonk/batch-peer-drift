"""Pure analysis for the alloc experiment (experiments/alloc/PREREG.md).

Test 1: does cache-dit skip step 4 on the wrong images? Variant turbo8
(FLUX.1-dev + Turbo LoRA, 8 steps, warmup 2), threshold 0.12, batch 1,
1024px. 32 prompts x seeds 0,1 = 64 samples, three arms per sample:
  A   uncached B=1 (reference)
  C   cached B=1, ordinary gate; the similarity shadow records the step-4
      relative residual diff (the score) next to the skip decision
  S4  static steps mask that skips exactly step 4

Per sample: cost = LPIPS(S4, A) -- not skipping costs 0 (the output equals
A). k = number of samples the ordinary rule skips (score < 0.12). Mean loss
of a policy = sum of cost over the samples it skips / n (n = 64 here):
  ordinary: the k lowest scores   (= the rule's skip set; asserted below)
  reversed: the k highest scores
  random:   k * mean(cost) / n (exact expectation)

Stdlib only -- importable without torch/numpy on any machine (the Modal GPU
function imports it inside the container; test_alloc.py runs it locally).

Per-sample record dicts (built by modal_alloc.py from manifest rows + LPIPS
metrics):
  sample_id, prompt_id, seed,
  score       step-4 relative residual diff from arm C's similarity shadow
              (None when the diff was non-finite or no eligible record exists)
  c_skipped   arm C skipped steps (0-based indices)
  cost        LPIPS(S4, A)
  lpips_c_s4  LPIPS(C, S4)   (sanity: where C skipped exactly [4])
  lpips_c_a   LPIPS(C, A)    (sanity: where C skipped nothing)

Metric notation follows bench/analyze.py: LPIPS(X, Y) compares X against
reference Y, i.e. loss_fn(Y_tensor, X_tensor).

Step indexing is 0-based and shared by the shadow's "step" field and
get_cached_steps() (bench/test_integration.py asserts the shadow's batch
decision equals the actual skipped steps), so "step 4" is index 4 in both
and the step-4 shadow record is exactly the decision about skipping step 4.
"""

import json
import math
import random
from collections import defaultdict

THRESHOLD = 0.12        # PREREG residual_diff_threshold
STEP = 4                # PREREG step (0-based index)
SANITY_TOL = 0.001      # PREREG sanity LPIPS tolerance
K_MIN = 8               # PREREG degenerate-k bound: 8 <= k <= n - 8 (56 for n=64)
ORDINARY_FACTOR = 0.85  # PREREG condition 1: reversed <= 0.85 * ordinary
RANDOM_FACTOR = 0.95    # PREREG condition 2: reversed <= 0.95 * random


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _finite(v):
    """True when v is a finite real number (None/NaN/inf/bool/strings: False)."""
    if v is None or isinstance(v, (bool, str, bytes)):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def mean(xs):
    xs = list(xs)
    if not xs:
        raise ValueError("mean of empty sequence")
    return sum(xs) / len(xs)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        raise ValueError("median of empty sequence")
    mid = n // 2
    return xs[mid] if n % 2 else 0.5 * (xs[mid - 1] + xs[mid])


def percentile(xs, q):
    """Linear-interpolated percentile (q in [0, 100])."""
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        raise ValueError("percentile of empty sequence")
    if n == 1:
        return xs[0]
    pos = (n - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


# ---------------------------------------------------------------------------
# Score extraction (arm C shadow records)
# ---------------------------------------------------------------------------

def extract_step_score(records, step=STEP, threshold=THRESHOLD):
    """The step-`step` relative residual diff from arm C's shadow records.

    Arm C runs at B=1, so the record's single row (row 0) is the sample and
    its per-row diff equals the batch diff the library decided on. Returns
      {"found", "score", "below", "batch_diff", "batch_decision"}.
    score is None when the diff was non-finite (the shadow's zero-denominator
    guard) or no eligible record exists for the step; the library's
    `diff < threshold` is False for non-finite diffs, so below=False then --
    faithful to the library's own decision. When several records share the
    step, the "Fn" prefix one wins (Bn_compute_blocks=0, so normally there
    is exactly one record per step).
    """
    matches = [r for r in (records or []) if r.get("step") == step]
    if not matches:
        return {"found": False, "score": None, "below": False,
                "batch_diff": None, "batch_decision": None}
    rec = next((r for r in matches if r.get("prefix") == "Fn"), matches[0])
    batch_raw = rec.get("batch_diff")
    # the library's own diff (B=1); row0 recompute can differ by bf16 rounding
    score = float(batch_raw) if _finite(batch_raw) else None
    return {
        "found": True,
        "score": score,
        "below": bool(score is not None and score < float(threshold)),
        "batch_diff": float(batch_raw) if _finite(batch_raw) else None,
        "batch_decision": rec.get("batch_decision"),
    }


# ---------------------------------------------------------------------------
# Policy losses (PREREG)
# ---------------------------------------------------------------------------

def policy_losses(scores, costs, sample_ids, threshold=THRESHOLD):
    """PREREG policy losses over one sample set.

    k = number of samples the ordinary rule skips (finite score < threshold).
    ordinary = the k lowest scores; reversed = the k highest scores; random =
    the exact expectation k * mean(cost) / n. A policy's loss = sum of cost
    over the samples it skips / n.

    Because exactly k scores are strictly below the threshold, the k lowest
    scores ARE the rule's skip set (values >= threshold, including ties at
    the threshold, always sort after them) -- asserted here defensively.

    Non-finite/None scores rank as +inf: they are never below the threshold
    (so never in the ordinary set) and they sort FIRST for `reversed`.
    Ties break by sample_id ascending, so every policy is deterministic.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("policy_losses of an empty sample set")
    if len(costs) != n or len(sample_ids) != n:
        raise ValueError("scores, costs and sample_ids must have equal length")
    scores = [float(s) if _finite(s) else None for s in scores]
    costs = [float(c) for c in costs]
    for c in costs:
        if not math.isfinite(c):
            raise ValueError(f"non-finite cost {c!r}")

    def rank_key(i, highest):
        v = scores[i]
        v = float("inf") if v is None else v
        return ((-v) if highest else v, sample_ids[i])

    rule = {i for i in range(n)
            if scores[i] is not None and scores[i] < float(threshold)}
    k = len(rule)
    ascending = sorted(range(n), key=lambda i: rank_key(i, highest=False))
    descending = sorted(range(n), key=lambda i: rank_key(i, highest=True))
    ordinary_idx = ascending[:k]
    reversed_idx = descending[:k]
    if set(ordinary_idx) != rule:
        raise ValueError(
            "internal error: the k lowest scores differ from the ordinary "
            "rule's skip set (score < threshold)")
    mean_cost = sum(costs) / n
    return {
        "n": n,
        "k": k,
        "threshold": float(threshold),
        "mean_cost": mean_cost,
        "ordinary": {
            "loss": sum(costs[i] for i in ordinary_idx) / n,
            "indices": ordinary_idx,
            "sample_ids": [sample_ids[i] for i in ordinary_idx],
        },
        "reversed": {
            "loss": sum(costs[i] for i in reversed_idx) / n,
            "indices": reversed_idx,
            "sample_ids": [sample_ids[i] for i in reversed_idx],
        },
        "random": {"loss": k * mean_cost / n},
    }


# ---------------------------------------------------------------------------
# Verdict (PREREG pass/fail)
# ---------------------------------------------------------------------------

def verdict(k, ordinary_loss, reversed_loss, random_loss, n,
            k_min=K_MIN, k_max=None,
            ordinary_factor=ORDINARY_FACTOR, random_factor=RANDOM_FACTOR):
    """The preregistered verdict. PASS only if ALL hold:
      1. reversed <= ordinary_factor * ordinary   (0.85)
      2. reversed <= random_factor * random       (0.95)
      3. k_min <= k <= k_max (default k_max = n - k_min; 8..56 for n=64)
    A degenerate k (condition 3 fails) reports INCONCLUSIVE; otherwise
    FAIL when condition 1 or 2 fails. Comparisons are the exact float <=
    as preregistered -- no epsilon, no post-hoc threshold changes.
    """
    if k_max is None:
        k_max = n - k_min
    c1 = reversed_loss <= ordinary_factor * ordinary_loss
    c2 = reversed_loss <= random_factor * random_loss
    degenerate = not (k_min <= k <= k_max)
    if degenerate:
        v = "INCONCLUSIVE"
    elif c1 and c2:
        v = "PASS"
    else:
        v = "FAIL"
    return {
        "verdict": v,
        "k": int(k),
        "n": int(n),
        "k_min": int(k_min),
        "k_max": int(k_max),
        "degenerate_k": bool(degenerate),
        "ordinary_loss": float(ordinary_loss),
        "reversed_loss": float(reversed_loss),
        "random_loss": float(random_loss),
        "condition_1_reversed_le_factor_ordinary": {
            "factor": float(ordinary_factor),
            "holds": bool(c1),
            "reversed": float(reversed_loss),
            "bound": float(ordinary_factor * ordinary_loss),
        },
        "condition_2_reversed_le_factor_random": {
            "factor": float(random_factor),
            "holds": bool(c2),
            "reversed": float(reversed_loss),
            "bound": float(random_factor * random_loss),
        },
    }


# ---------------------------------------------------------------------------
# Sanity checks (PREREG: any failure = run invalid)
# ---------------------------------------------------------------------------

def sanity_checks(rows, threshold=THRESHOLD, step=STEP, tol=SANITY_TOL):
    """The three preregistered sanity checks over per-sample records:
      1. for every sample, (step in C skipped) == (score < threshold)
         (a None/non-finite score means below=False, matching the library)
      2. where C skipped exactly [step]: LPIPS(C, S4) <= tol
      3. where C skipped nothing:        LPIPS(C, A) <= tol
    Returns {"passed", "failures", "n_samples", "n_skipped_exactly_step",
    "n_skipped_nothing", ...}. Any failure invalidates the run.
    """
    failures = []
    n_exact = 0
    n_none = 0
    for r in rows:
        sid = r.get("sample_id")
        skipped = sorted(int(s) for s in (r.get("c_skipped") or []))
        score = r.get("score")
        below = _finite(score) and float(score) < float(threshold)
        if (step in skipped) != below:
            failures.append(
                f"{sid}: (step {step} in C skipped) == {step in skipped} != "
                f"(score < {threshold}) == {below} (score={score!r})")
        if skipped == [step]:
            n_exact += 1
            v = r.get("lpips_c_s4")
            if not _finite(v) or float(v) > float(tol):
                failures.append(
                    f"{sid}: C skipped exactly [{step}] but LPIPS(C, S4) = "
                    f"{v!r} > {tol}")
        if skipped == []:
            n_none += 1
            v = r.get("lpips_c_a")
            if not _finite(v) or float(v) > float(tol):
                failures.append(
                    f"{sid}: C skipped nothing but LPIPS(C, A) = {v!r} > {tol}")
    return {
        "passed": not failures,
        "failures": failures,
        "n_samples": len(rows),
        "n_skipped_exactly_step": n_exact,
        "n_skipped_nothing": n_none,
        "threshold": float(threshold),
        "step": int(step),
        "tol": float(tol),
    }


# ---------------------------------------------------------------------------
# Spearman correlation of score vs cost
# ---------------------------------------------------------------------------

def _average_ranks(values):
    """1-based average (mid) ranks; ties share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    """Spearman rank correlation (average ranks for ties), pairwise-complete:
    pairs with a non-finite/None value on either side are dropped. Returns
    None when fewer than 2 usable pairs remain or either side is constant
    (the correlation is undefined there)."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if _finite(x) and _finite(y)]
    if len(pairs) < 2:
        return None
    rx = _average_ranks([p[0] for p in pairs])
    ry = _average_ranks([p[1] for p in pairs])
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0.0 or syy == 0.0:
        return None
    return sxy / math.sqrt(sxx * syy)


# ---------------------------------------------------------------------------
# Prompt-clustered bootstrap of (reversed - ordinary)
# ---------------------------------------------------------------------------

def bootstrap_ci(rows, n_boot=2000, seed=0, alpha=0.05, threshold=THRESHOLD):
    """Prompt-clustered percentile bootstrap CI of (reversed - ordinary).

    Clusters are prompt_ids; all samples of a drawn prompt enter together
    (with repetition), preserving within-prompt correlation. Each replicate
    recomputes the FULL statistic on the resampled multiset -- k, both skip
    sets and both losses (denominator = the replicate's own sample count) --
    then takes reversed_loss - ordinary_loss. Deterministic for a given
    seed. Returns {"statistic", "point", "lo", "hi", "n_boot", "seed",
    "alpha", "n_clusters"}."""
    if not rows:
        raise ValueError("bootstrap of empty rows")
    by_cluster = defaultdict(list)
    for i, r in enumerate(rows):
        by_cluster[r.get("prompt_id")].append(i)
    cluster_ids = sorted(by_cluster)

    def stat(idxs):
        pl = policy_losses(
            [rows[i].get("score") for i in idxs],
            [rows[i].get("cost") for i in idxs],
            [rows[i].get("sample_id") for i in idxs],
            threshold=threshold)
        return pl["reversed"]["loss"] - pl["ordinary"]["loss"]

    point = stat(list(range(len(rows))))
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        drawn = [cluster_ids[rng.randrange(len(cluster_ids))]
                 for _ in range(len(cluster_ids))]
        idxs = [i for c in drawn for i in by_cluster[c]]
        boots.append(stat(idxs))
    lo = percentile(boots, 100.0 * alpha / 2.0)
    hi = percentile(boots, 100.0 * (1.0 - alpha / 2.0))
    return {
        "statistic": "reversed - ordinary",
        "point": point,
        "lo": lo,
        "hi": hi,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "n_clusters": len(cluster_ids),
    }


# ---------------------------------------------------------------------------
# Per-sample table and report assembly
# ---------------------------------------------------------------------------

def per_sample_table(rows, threshold=THRESHOLD, step=STEP):
    """One dict per sample for the report: score, gate decision, C's skipped
    steps, cost, and membership in the ordinary/reversed skip sets."""
    pl = policy_losses([r.get("score") for r in rows],
                       [r.get("cost") for r in rows],
                       [r.get("sample_id") for r in rows],
                       threshold=threshold)
    ordinary_set = set(pl["ordinary"]["indices"])
    reversed_set = set(pl["reversed"]["indices"])
    table = []
    for i, r in enumerate(rows):
        score = r.get("score")
        skipped = sorted(int(s) for s in (r.get("c_skipped") or []))
        table.append({
            "sample_id": r.get("sample_id"),
            "prompt_id": r.get("prompt_id"),
            "seed": r.get("seed"),
            "score": float(score) if _finite(score) else None,
            "below_threshold": bool(_finite(score)
                                    and float(score) < float(threshold)),
            "c_skipped": skipped,
            "step_in_c_skipped": step in skipped,
            "cost": float(r.get("cost")),
            "ordinary_skip": i in ordinary_set,
            "reversed_skip": i in reversed_set,
        })
    table.sort(key=lambda t: (t["sample_id"] is None, t["sample_id"]))
    return table


def build_report(rows, config, smoke=False, n_boot=2000, seed=0,
                 threshold=THRESHOLD, step=STEP, k_min=K_MIN):
    """Assemble the full report dict (pure). `config` is the run
    configuration dict recorded by the caller (variant, threshold, steps,
    revisions, ...). Smoke skips the pass/fail verdict (verdict=None,
    verdict_skipped=True) but still reports sanity, losses, bootstrap,
    Spearman and the per-sample table. A sanity failure marks the run
    INVALID regardless of the policy conditions."""
    sanity = sanity_checks(rows, threshold=threshold, step=step)
    scores = [r.get("score") for r in rows]
    costs = [r.get("cost") for r in rows]
    ids = [r.get("sample_id") for r in rows]
    pl = policy_losses(scores, costs, ids, threshold=threshold)
    v = verdict(pl["k"], pl["ordinary"]["loss"], pl["reversed"]["loss"],
                pl["random"]["loss"], pl["n"], k_min=k_min)
    if not sanity["passed"]:
        v = dict(v)
        v["verdict"] = "INVALID"
        v["invalid_because"] = ("sanity check failure(s): "
                                + "; ".join(sanity["failures"][:10]))
    return {
        "experiment": (config or {}).get("experiment", "alloc-turbo8"),
        "config": config,
        "n_samples": pl["n"],
        "sanity": sanity,
        "run_valid": sanity["passed"],
        "k": pl["k"],
        "losses": {
            "ordinary": pl["ordinary"]["loss"],
            "reversed": pl["reversed"]["loss"],
            "random": pl["random"]["loss"],
            "mean_cost": pl["mean_cost"],
        },
        "skip_sets": {
            "ordinary": pl["ordinary"]["sample_ids"],
            "reversed": pl["reversed"]["sample_ids"],
        },
        "verdict": None if smoke else v,
        "verdict_skipped": bool(smoke),
        "spearman_score_vs_cost": spearman(scores, costs),
        "bootstrap_reversed_minus_ordinary": bootstrap_ci(
            rows, n_boot=n_boot, seed=seed, threshold=threshold),
        "per_sample": per_sample_table(rows, threshold=threshold, step=step),
    }


def render_report_md(report):
    """Render a report dict from build_report as markdown (pure)."""
    cfg = report.get("config") or {}
    lines = []
    a = lines.append
    a("# Alloc experiment report -- does cache-dit skip step 4 on the wrong images?")
    a("")
    a("Preregistered in `PREREG.md` before any run; no threshold, step or")
    a("metric changes after seeing results.")
    a("")
    a("## Configuration")
    a("")
    a(f"- experiment: {report.get('experiment')}")
    a(f"- results dir: {cfg.get('results_dir')}")
    a(f"- variant: {cfg.get('variant')} "
      f"({cfg.get('steps')} steps, guidance {cfg.get('guidance')}, "
      f"warmup {cfg.get('max_warmup_steps')}, {cfg.get('height')}x{cfg.get('width')}, "
      f"batch {cfg.get('batch_size')})")
    a(f"- threshold: {cfg.get('threshold')}; step under test: {cfg.get('step')} (0-based)")
    a(f"- seeds: {cfg.get('seeds')}; samples: {report.get('n_samples')}"
      + (" (SMOKE)" if cfg.get("smoke") else ""))
    a(f"- revisions: {json.dumps(cfg.get('revisions'))}")
    a("")
    a("## Run validity (sanity)")
    a("")
    s = report.get("sanity") or {}
    a(f"- passed: {s.get('passed')} "
      f"(n={s.get('n_samples')}, C skipped exactly [{s.get('step')}]: "
      f"{s.get('n_skipped_exactly_step')}, C skipped nothing: "
      f"{s.get('n_skipped_nothing')})")
    for f in (s.get("failures") or []):
        a(f"- FAILURE: {f}")
    a("")
    a("## Verdict")
    a("")
    if report.get("verdict_skipped"):
        a("Skipped (smoke run).")
    else:
        v = report.get("verdict") or {}
        a(f"**{v.get('verdict')}**")
        a("")
        a(f"- k = {v.get('k')} (allowed {v.get('k_min')}..{v.get('k_max')}; "
          f"degenerate: {v.get('degenerate_k')})")
        c1 = v.get("condition_1_reversed_le_factor_ordinary") or {}
        c2 = v.get("condition_2_reversed_le_factor_random") or {}
        a(f"- condition 1: reversed ({c1.get('reversed'):.6f}) <= "
          f"{c1.get('factor')} * ordinary ({c1.get('bound'):.6f}): {c1.get('holds')}")
        a(f"- condition 2: reversed ({c2.get('reversed'):.6f}) <= "
          f"{c2.get('factor')} * random ({c2.get('bound'):.6f}): {c2.get('holds')}")
        if v.get("invalid_because"):
            a(f"- {v['invalid_because']}")
    a("")
    a("## Policy losses (mean cost over skipped samples / n)")
    a("")
    L = report.get("losses") or {}
    a("| policy | loss |")
    a("|---|---|")
    a(f"| ordinary (k lowest scores) | {L.get('ordinary'):.6f} |")
    a(f"| reversed (k highest scores) | {L.get('reversed'):.6f} |")
    a(f"| random (exact expectation) | {L.get('random'):.6f} |")
    a(f"| mean cost over all samples | {L.get('mean_cost'):.6f} |")
    a("")
    b = report.get("bootstrap_reversed_minus_ordinary") or {}
    a("## Prompt-clustered bootstrap 95% CI of (reversed - ordinary)")
    a("")
    a(f"- point: {b.get('point'):.6f}, CI: [{b.get('lo'):.6f}, {b.get('hi'):.6f}] "
      f"({b.get('n_boot')} replicates, seed {b.get('seed')}, "
      f"{b.get('n_clusters')} prompt clusters)")
    a("")
    sp = report.get("spearman_score_vs_cost")
    a("## Spearman correlation of score vs cost")
    a("")
    a(f"- {sp if sp is None else round(sp, 6)}"
      + (" (undefined: constant input or too few usable pairs)" if sp is None else ""))
    a("")
    a("## Per-sample table")
    a("")
    a("| sample | prompt | seed | score | below | C skipped | cost | ordinary | reversed |")
    a("|---|---|---|---|---|---|---|---|---|")
    for t in report.get("per_sample") or []:
        score = t.get("score")
        a(f"| {t.get('sample_id')} | {t.get('prompt_id')} | {t.get('seed')} | "
          f"{score if score is None else round(score, 6)} | {t.get('below_threshold')} | "
          f"{t.get('c_skipped')} | {t.get('cost'):.6f} | "
          f"{t.get('ordinary_skip')} | {t.get('reversed_skip')} |")
    a("")
    return "\n".join(lines)
