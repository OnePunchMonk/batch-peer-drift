#!/usr/bin/env python3
"""Stage-1 bench analysis (pure; numpy/torch/lpips only for image metrics).

Reads a results dir produced by run_bench.py (manifest.jsonl + png/ +
run_config.json) and computes, per variant:

  PRIMARY: harm_i = mean over compositions of
      [LPIPS(F_i,c,A_i) - LPIPS(C_i,A_i)]
    where arm F replays, at B=1, the exact skip pattern the shared batch
    decision (arm D) produced for that sample and composition. All terms are
    B=1, so batching numerical drift cancels. Reported with median, bootstrap
    95% CI clustered by prompt, p90, max and per-composition values, plus the
    per (sample, composition) WORST harm -- not only the
    composition average -- for both the full-image and the tiled (local)
    metric.

  SECONDARY: the old B-subtracted excess
      excess_i = [LPIPS(D_i,A_i) - LPIPS(C_i,A_i)] - [LPIPS(B_i,A_i) - 0]
    and raw LPIPS(D,A), LPIPS(B,A), LPIPS(D,B), LPIPS(C,A), LPIPS(F,A).

  Replay check: max LPIPS(R,C) over samples; arm R replays each
    C sample's own schedule as a static mask at B=1. If max > 0.005 the static
    mask did not reproduce the dynamic run and the analysis FAILs (exit code
    1) after writing the report.

  Disagreement:
    - actual_disagreement: XOR of the D vs C skipped-step schedules over
      eligible (non-warmup) steps: flips / (rows * (steps - warmup)). This is
      what the shared batch decision ACTUALLY changed relative to the
      independent per-request decision, and it is what the stop gate uses.
    - the shadow rate is kept but named "shadow (in-batch trajectory)": the
      fraction of eligible shadow-logged row decisions (diff_i < threshold)
      that disagree with the batch decision inside the batched run. The old
      shadow-based gate verdict is printed separately (superseded).

  SPEC.md additions:
    - peer_dependence: number of samples whose D schedule differs across
      compositions (the shared decision depended on its peers).
    - direct drift: LPIPS(F_{i,c}, C_i) for all (i,c) -- both B=1 -- with a
      summary for changed-schedule pairs (D skipped != C skipped): median,
      p90, max, counts > 0.01 and > 0.05.
    - matched static comparison: LPIPS(E_i,A_i) - LPIPS(D_{i,0},A_i), both
      batched with the composition-0 grouping.
    - local metric: tiled LPIPS (4x4 tiles of 256px at 1024, max over tiles)
      for the direct drift and the harm, to catch text/face damage a
      full-image average hides.
    - report.md: a short markdown table of all of the above plus a
      worst-case gallery (top 8 pairs by per-pair harm) with PNG links.
    - --allow-missing-arms B,R,E: arms that may be entirely absent (e.g. a
      threshold sweep that skips arms). Never silent: the absent arms are
      listed in the report and every section/gate needing them says
      "not evaluated".

  E vs C: median of the SIGNED paired difference
    LPIPS(E_i,A_i) - LPIPS(C_i,A_i), plus mean computed steps of E and D.

Predeclared gates (printed, also written to the report JSON), SPEC.md:
  STOP if median harm < 0.01 AND actual disagreement < 5%.
  STOP if median(LPIPS(E,A) - LPIPS(C,A)) <= 0.01 (signed) AND E computes no
  more steps than D on average (signed comparison; no wall-time gate).
A gate whose inputs are missing is "not evaluated", never silently passed.

The exact full matrix is required: the expected
sample ids come from prompts.json x the run_config seeds -- the prompts hash
recorded in run_config.json is verified first -- never from "whatever is in
the manifest"; every arm (A,B,C,D,E,F,R), every expected sample, all
compositions for D and F must be present, else this errors out (except arms
listed in --allow-missing-arms, which may be entirely absent). The derived
arms' schedules are verified against the current source rows:
F/R rows must record their source D/C skipped steps plus a matching mask,
and arm E's mask must equal the mask recomputed from exactly all C samples
. Each F/R/E row's actual skipped_steps must also equal the
zeros of its mask/source schedule, and its steps_computed must equal
num_steps - len(skipped_steps). No inf/NaN appears in the JSON output (PSNR is capped at
100, LPIPS is checked finite, json.dump uses allow_nan=False).

The statistics are pure functions of plain data (unit-tested in
test_bench.py); torch/lpips/PIL are imported lazily inside the image-metric
loader so this module imports cleanly on a CPU-only machine.

Example:
  python bench/analyze.py --results bench/results/dev
  python bench/analyze.py --results bench/results/dev --allow-missing-arms B,R,E
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as common

GATE_HARM_LPIPS = 0.01
GATE_DISAGREEMENT = 0.05
GATE_E_C_LPIPS = 0.01
REPLAY_MAX_LPIPS = 0.005
PSNR_CAP = 100.0
# direct-drift count thresholds
DRIFT_COUNT_THRESHOLDS = (0.01, 0.05)
# tiled (local) LPIPS: 4x4 tiles of 256px at 1024px; smaller images fall
# back to one full-image tile below TILE_MIN_PX per tile
TILE_GRID = 4
TILE_MIN_PX = 64
GALLERY_TOP_K = 8

REQUIRED_ARMS = ("A", "B", "C", "D", "E", "F", "R")
# arms with exactly one record per sample, and that record's composition
SINGLE_ARM_COMPOSITION = {"A": None, "B": 0, "C": None, "E": 0, "R": None}
# arms with one record per sample per composition
COMPOSITED_ARMS = ("D", "F")
# a present derived arm requires its source arm
DERIVED_SOURCE_ARM = {"E": "C", "F": "D", "R": "C"}


# ---------------------------------------------------------------------------
# Manifest indexing and full-matrix validation
# ---------------------------------------------------------------------------

def index_records(lines):
    """(variant, sample_id) -> {arm: [records]} (D and F have one record per
    composition)."""
    index = defaultdict(lambda: defaultdict(list))
    for line in lines:
        index[(line["variant"], line["sample_id"])][line["arm"]].append(line)
    return index


def validate_full_matrix(lines, n_compositions, expected_sample_ids,
                         allow_missing=()):
    """Require the exact full matrix: the manifest
    must contain EXACTLY the expected sample ids (prompts.json x run_config
    seeds) -- none missing, none unexpected -- and for every expected sample
    every arm, with all compositions for D and F. Returns a list of error
    strings; empty means the matrix is complete.

    `allow_missing` (SPEC.md, --allow-missing-arms) lists arms that may
    be ENTIRELY absent from a variant. An allowed arm that is partially
    present is still validated in full, and a present derived arm whose
    source arm is absent is always an error."""
    errors = []
    index = index_records(lines)
    variants = sorted({k[0] for k in index})
    if not variants:
        return ["manifest has no records"]
    allow_missing = set(allow_missing or ())
    expected_set = set(expected_sample_ids)
    expected_comps = list(range(n_compositions))
    for variant in variants:
        present = {sid for (v, sid) in index if v == variant}
        missing = sorted(expected_set - present)
        extra = sorted(present - expected_set)
        if missing:
            errors.append(f"{variant}: missing expected samples {missing}")
        if extra:
            errors.append(f"{variant}: unexpected samples {extra}; expected "
                          f"exactly the prompts.json x seeds matrix")
        arms_in_variant = set()
        for (v, sid), arms in index.items():
            if v == variant:
                arms_in_variant.update(arms.keys())
        for arm, src in sorted(DERIVED_SOURCE_ARM.items()):
            if arm in arms_in_variant and src not in arms_in_variant:
                errors.append(f"{variant}: arm {arm} is present but its "
                              f"source arm {src} is missing")
        per_sample = {sid: arms for (v, sid), arms in index.items()
                      if v == variant}
        for sid in sorted(expected_set & present):
            arms = per_sample[sid]
            for arm in REQUIRED_ARMS:
                records = arms.get(arm) or []
                if (not records and arm in allow_missing
                        and arm not in arms_in_variant):
                    continue  # entirely absent and explicitly allowed
                if arm in COMPOSITED_ARMS:
                    comps = sorted((r.get("composition") for r in records),
                                   key=lambda c: (c is None, c))
                    if comps != expected_comps:
                        errors.append(
                            f"{variant}/{sid}: arm {arm} has compositions "
                            f"{comps}, expected {expected_comps}")
                else:
                    want = SINGLE_ARM_COMPOSITION[arm]
                    if len(records) != 1 or records[0].get("composition") != want:
                        errors.append(
                            f"{variant}/{sid}: arm {arm} has {len(records)} "
                            f"record(s) with composition "
                            f"{[r.get('composition') for r in records]}, "
                            f"expected exactly one with composition {want}")
    return errors


def check_prompts_hash(run_config, prompts_path):
    """the prompts file must hash to the value recorded in
    run_config.json, otherwise the expected sample matrix is unknown."""
    stored = run_config.get("prompts_sha256")
    if stored is None:
        raise ValueError(
            "run_config.json has no prompts_sha256; cannot verify the prompt set")
    current = common.prompts_hash(prompts_path)
    if stored != current:
        raise ValueError(
            f"prompts.json hash mismatch: run_config.json records {stored} but "
            f"{prompts_path} hashes to {current}; refusing to analyze")


def expected_sample_ids(run_config, prompts):
    """the expected sample ids are prompts.json (truncated to
    the smoke subset when run_config says smoke) x the run_config seeds."""
    if run_config.get("smoke"):
        prompts = prompts[:common.SMOKE["num_prompts"]]
    seeds = run_config.get("seeds")
    if not seeds:
        raise ValueError(
            "run_config.json has no seeds; cannot derive the expected sample matrix")
    return [s["sample_id"] for s in common.build_samples(prompts, seeds)]


def _check_replay_row(variant, sid, arm, comp, rec, current_skipped, steps):
    """Error strings for one F/R row verified against its current source
    skipped steps."""
    where = (f"{variant}/{sid}: arm {arm}"
             + (f" composition {comp}" if comp is not None else ""))
    if current_skipped is None:
        return [f"{where} has no source row to verify against"]
    recorded = rec.get("source_skipped_steps")
    if recorded is None:
        return [f"{where} records no source_skipped_steps (stale row format)"]
    if sorted(int(s) for s in recorded) != current_skipped:
        return [f"{where} recorded source skipped steps {recorded} != "
                f"current source {current_skipped}"]
    try:
        want_mask = common.mask_from_skipped(steps, current_skipped)
    except ValueError as e:
        return [f"{where}: cannot rebuild the mask from the current source: {e}"]
    if rec.get("steps_mask") != want_mask:
        return [f"{where} steps_mask does not match the mask built from the "
                f"current source skipped steps"]
    return []


def _check_actual_schedule(variant, sid, arm, comp, rec, expected_skipped):
    """Error strings for one derived (E/F/R) row's OWN recorded schedule: its
    actual skipped_steps must equal the zeros of its mask/source schedule
    (expected_skipped; None skips that comparison) and its steps_computed
    must equal num_steps - len(skipped_steps)."""
    where = (f"{variant}/{sid}: arm {arm}"
             + (f" composition {comp}" if comp is not None else ""))
    raw = rec.get("skipped_steps")
    if raw is None:
        return [f"{where} records no skipped_steps"]
    actual = sorted(int(s) for s in raw)
    errors = []
    if expected_skipped is not None and actual != list(expected_skipped):
        errors.append(
            f"{where} actual skipped_steps {actual} != the zeros of its "
            f"mask/source schedule {list(expected_skipped)}")
    num_steps = rec.get("num_steps")
    computed = rec.get("steps_computed")
    if num_steps is None or computed is None:
        errors.append(
            f"{where} lacks num_steps/steps_computed; cannot verify "
            f"steps_computed == num_steps - len(skipped_steps)")
    elif int(computed) != int(num_steps) - len(actual):
        errors.append(
            f"{where} steps_computed {computed} != num_steps {num_steps} - "
            f"len(skipped_steps) {len(actual)}")
    return errors


def verify_derived_schedules(lines, *, steps, warmup, expected_sample_ids,
                             allow_missing=()):
    """verify the derived arms' recorded schedules against the
    CURRENT source rows; returns a list of error strings (empty means every
    derived schedule matches its source).

    - F rows must record the D row's current skipped_steps (same sample and
      composition) as source_skipped_steps and a steps_mask built from it.
    - R rows must record the C row's current skipped_steps the same way.
    - E rows must carry the mask recomputed from exactly all C samples
     .
    - Every F/R/E row's ACTUAL skipped_steps must equal the zeros of its
      mask/source schedule, and its steps_computed must equal
      num_steps - len(skipped_steps).

    `allow_missing`: a derived arm that is entirely absent and
    explicitly allowed is not verified (there is nothing to verify); a
    present derived arm is always verified against its source."""
    errors = []
    allow_missing = set(allow_missing or ())
    index = index_records(lines)
    for variant in sorted({k[0] for k in index}):
        vindex = {k: arms for k, arms in index.items() if k[0] == variant}
        d_skipped = {}
        c_rows = []
        c_skipped = {}
        for (v, sid), arms in vindex.items():
            for rec in arms.get("D") or []:
                d_skipped[(rec.get("composition"), sid)] = sorted(
                    int(s) for s in (rec.get("skipped_steps") or []))
            for rec in arms.get("C") or []:
                c_rows.append(rec)
                c_skipped[sid] = sorted(
                    int(s) for s in (rec.get("skipped_steps") or []))
        for (v, sid), arms in sorted(vindex.items()):
            for rec in arms.get("F") or []:
                comp = rec.get("composition")
                src = d_skipped.get((comp, sid))
                errors.extend(_check_replay_row(
                    variant, sid, "F", comp, rec, src, steps))
                errors.extend(_check_actual_schedule(
                    variant, sid, "F", comp, rec, src))
            for rec in arms.get("R") or []:
                src = c_skipped.get(sid)
                errors.extend(_check_replay_row(
                    variant, sid, "R", None, rec, src, steps))
                errors.extend(_check_actual_schedule(
                    variant, sid, "R", None, rec, src))
        e_rows_exist = any(arms.get("E") for arms in vindex.values())
        if not e_rows_exist and "E" in allow_missing:
            continue  # arm E entirely absent and explicitly allowed
        try:
            want_mask = common.e_mask_from_c_rows(
                c_rows, expected_sample_ids, steps, warmup)
        except ValueError as e:
            errors.append(f"{variant}: arm E mask cannot be recomputed from "
                          f"the current C rows: {e}")
        else:
            e_skipped = common.skipped_from_mask(want_mask)
            for (v, sid), arms in sorted(vindex.items()):
                for rec in arms.get("E") or []:
                    if rec.get("steps_mask") != want_mask:
                        errors.append(
                            f"{variant}/{sid}: arm E steps_mask does not match "
                            f"the mask recomputed from the current C rows")
                    errors.extend(_check_actual_schedule(
                        variant, sid, "E", rec.get("composition"), rec,
                        e_skipped))
    return errors


# ---------------------------------------------------------------------------
# Image metrics (lazy heavy imports)
# ---------------------------------------------------------------------------

def _load_image_tensor(path):
    import torch
    from PIL import Image
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def tiled_lpips(loss_fn, ref, img, grid=TILE_GRID, min_tile=TILE_MIN_PX):
    """Max LPIPS over a grid x grid tiling of the image (4x4 tiles of 256px
    at 1024px) -- the local metric that catches localized
    damage (text, faces) a full-image average hides.

    Falls back to a single full-image tile when the tiles would be smaller
    than min_tile px. `ref`/`img` are [1,3,H,W] float tensors in [0,1] on the
    loss_fn's device. Raises ValueError on a non-finite value."""
    import torch
    _, _, h, w = ref.shape
    if min(h, w) // grid < min_tile:
        boxes = [(0, h, 0, w)]
    else:
        hs = [i * h // grid for i in range(grid + 1)]
        ws = [i * w // grid for i in range(grid + 1)]
        boxes = [(hs[i], hs[i + 1], ws[j], ws[j + 1])
                 for i in range(grid) for j in range(grid)]
    best = None
    with torch.no_grad():
        for (y0, y1, x0, x1) in boxes:
            v = float(loss_fn(ref[..., y0:y1, x0:x1] * 2 - 1,
                              img[..., y0:y1, x0:x1] * 2 - 1).item())
            if best is None or v > best:
                best = v
    if best is None or not math.isfinite(best):
        raise ValueError("non-finite tiled LPIPS")
    return best


def compute_all_metrics(results_dir, lines, device=None):
    """LPIPS(alex) + PSNR for every needed pair, plus the SPEC.md
    additions: the direct-drift pairs LPIPS(F_{i,c}, C_i) and the tiled
    (local) LPIPS for the harm terms (arms C and F vs A) and the direct
    drift.

    Returns {"vs_a": {(variant, sample_id, arm, composition): {...}},
             "r_vs_c": {(variant, sample_id): {...}},
             "d_vs_b": {(variant, sample_id, composition): {...}},
             "f_vs_c": {(variant, sample_id, composition): {...}}}.
    vs_a entries for arms C and F (and A) and all f_vs_c entries also carry
    "tiled_lpips". PSNR is capped at PSNR_CAP (identical images score the
    cap, not inf) and LPIPS is verified finite (no inf/NaN in
    the output)."""
    import torch
    import lpips

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

    def compare(ref, img, what, tiled=False):
        ref = ref.to(device)
        img = img.to(device)
        with torch.no_grad():
            lp = float(loss_fn(ref * 2 - 1, img * 2 - 1).item())
        if not math.isfinite(lp):
            raise ValueError(f"non-finite LPIPS for {what}")
        mse = float(((ref - img) ** 2).mean().item())
        psnr = PSNR_CAP if mse == 0.0 else min(-10.0 * math.log10(mse), PSNR_CAP)
        out = {"lpips": lp, "psnr": float(psnr)}
        if tiled:
            out["tiled_lpips"] = tiled_lpips(loss_fn, ref, img)
        return out

    def load(rel):
        return _load_image_tensor(os.path.join(results_dir, rel))

    index = index_records(lines)
    vs_a, r_vs_c, d_vs_b, f_vs_c = {}, {}, {}, {}
    for (variant, sid), arms in sorted(index.items()):
        a_records = arms.get("A")
        if not a_records:
            raise ValueError(f"missing arm A reference for {variant}/{sid}")
        ref = load(a_records[0]["image"])
        for arm, records in arms.items():
            for rec in records:
                key = (variant, sid, arm, rec.get("composition"))
                if arm == "A":
                    vs_a[key] = {"lpips": 0.0, "psnr": PSNR_CAP,
                                 "tiled_lpips": 0.0}
                    continue
                # tiled (local) LPIPS for the harm terms (C and F vs A)
                vs_a[key] = compare(ref, load(rec["image"]),
                                    f"{variant}/{sid}/{arm} vs A",
                                    tiled=(arm in ("C", "F")))
        if "R" in arms and "C" in arms:
            r_vs_c[(variant, sid)] = compare(
                load(arms["C"][0]["image"]), load(arms["R"][0]["image"]),
                f"{variant}/{sid}/R vs C")
        if "D" in arms and "B" in arms:
            b_img = load(arms["B"][0]["image"])
            for rec in arms["D"]:
                d_vs_b[(variant, sid, rec.get("composition"))] = compare(
                    b_img, load(rec["image"]),
                    f"{variant}/{sid}/D c{rec.get('composition')} vs B")
        if "F" in arms and "C" in arms:
            # direct drift: LPIPS(F_{i,c}, C_i); both B=1 runs
            c_img = load(arms["C"][0]["image"])
            for rec in arms["F"]:
                f_vs_c[(variant, sid, rec.get("composition"))] = compare(
                    c_img, load(rec["image"]),
                    f"{variant}/{sid}/F c{rec.get('composition')} vs C",
                    tiled=True)
    return {"vs_a": vs_a, "r_vs_c": r_vs_c, "d_vs_b": d_vs_b,
            "f_vs_c": f_vs_c}


# ---------------------------------------------------------------------------
# Pure statistics
# ---------------------------------------------------------------------------

def _mean(xs):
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


def compute_harm(vs_a, index):
    """PRIMARY per-sample harm:

        harm_i = mean over compositions c of [LPIPS(F_i,c,A_i) - LPIPS(C_i,A_i)]

    All terms are B=1 runs. Returns {variant: {sample_id: {"harm", "per_composition",
    "f", "c"}}}. Raises ValueError listing every missing pair.
    """
    result = defaultdict(dict)
    missing = []
    for (variant, sid), arms in sorted(index.items()):
        c_records = arms.get("C") or []
        f_records = arms.get("F") or []
        if not c_records or not f_records:
            missing.append(f"{variant}/{sid}: missing arm C or F")
            continue
        c_key = (variant, sid, "C", c_records[0].get("composition"))
        if c_key not in vs_a:
            missing.append(f"{variant}/{sid}: no metric for arm C")
            continue
        c = vs_a[c_key]["lpips"]
        per_comp = {}
        f_vals = []
        for rec in f_records:
            key = (variant, sid, "F", rec.get("composition"))
            if key not in vs_a:
                missing.append(f"{variant}/{sid}: no metric for arm F "
                               f"composition {rec.get('composition')}")
                continue
            f_lp = vs_a[key]["lpips"]
            per_comp[rec.get("composition")] = f_lp - c
            f_vals.append(f_lp)
        if len(per_comp) != len(f_records):
            continue
        result[variant][sid] = {
            "harm": _mean(per_comp.values()),
            "per_composition": per_comp,
            "f": _mean(f_vals),
            "c": c,
        }
    if missing:
        raise ValueError("missing pairs:\n  " + "\n  ".join(missing))
    return dict(result)


def harm_pairs(harm):
    """Flatten one variant's compute_harm output {sample_id: entry} to
    per-(sample, composition) harm values {"<sid>/c<comp>": harm} (SPEC.md
    A: the per-pair worst harm, not only the composition average)."""
    pairs = {}
    for sid, entry in sorted(harm.items()):
        for comp, v in sorted((entry.get("per_composition") or {}).items(),
                             key=lambda kv: (kv[0] is None, kv[0])):
            pairs[f"{sid}/c{comp}"] = v
    return pairs


def tiled_harm_pairs(vs_a, index):
    """Per-(sample, composition) TILED harm for one variant:
    tiledLPIPS(F_{i,c},A_i) - tiledLPIPS(C_i,A_i) -- the local (4x4-tiled)
    metric for the primary harm. Pairs whose C metric carries no tiled value
    are skipped; an F row without a tiled metric while its C row has one is
    an error. Returns {"<sid>/c<comp>": harm}."""
    pairs = {}
    missing = []
    for (variant, sid), arms in sorted(index.items()):
        c_records = arms.get("C") or []
        f_records = arms.get("F") or []
        if not c_records or not f_records:
            continue
        c_m = vs_a.get((variant, sid, "C", c_records[0].get("composition")))
        if c_m is None or c_m.get("tiled_lpips") is None:
            continue
        for rec in f_records:
            comp = rec.get("composition")
            f_m = vs_a.get((variant, sid, "F", comp))
            if f_m is None or f_m.get("tiled_lpips") is None:
                missing.append(f"{variant}/{sid}: no tiled metric for arm F "
                               f"composition {comp}")
                continue
            pairs[f"{sid}/c{comp}"] = f_m["tiled_lpips"] - c_m["tiled_lpips"]
    if missing:
        raise ValueError("missing tiled pairs:\n  " + "\n  ".join(missing))
    return pairs


def summarize_pairs(pairs):
    """Summary of per-pair values {"<sid>/c<comp>": value}:
    the worst composition per sample, the overall worst pair, p90 and max.
    Ties break deterministically by pair name."""
    by_sample = defaultdict(dict)
    for name, v in pairs.items():
        sid, _, comp = name.rpartition("/c")
        by_sample[sid][comp] = v
    per_sample_worst = {}
    for sid, comps in sorted(by_sample.items()):
        comp, v = sorted(comps.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        per_sample_worst[sid] = {"composition": comp, "harm": v}
    vals = list(pairs.values())
    worst = None
    if pairs:
        name, v = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        worst = {"pair": name, "harm": v}
    return {
        "per_pair": dict(sorted(pairs.items())),
        "per_sample_worst": per_sample_worst,
        "worst_pair": worst,
        "p90": percentile(vals, 90) if vals else None,
        "max": max(vals) if vals else None,
    }


def compute_excess(vs_a, index, required_arms=("A", "B", "C", "D")):
    """SECONDARY per-sample excess LPIPS of the shared decision (D) over the
    independent decision (C), net of batching drift (B):

        excess_i = [LPIPS(D_i,A_i) - LPIPS(C_i,A_i)] - [LPIPS(B_i,A_i) - 0]

    D_i (and B_i/C_i if duplicated) are averaged over compositions/records.
    Returns {variant: {sample_id: {"excess", "d", "c", "b", "n_compositions"}}}.
    Raises ValueError listing every missing pair.
    """
    result = defaultdict(dict)
    missing = []
    for (variant, sid), arms in sorted(index.items()):
        terms = {}
        for arm in required_arms:
            records = arms.get(arm)
            if not records:
                missing.append(f"{variant}/{sid}: missing arm {arm}")
                continue
            values = []
            for rec in records:
                key = (variant, sid, arm, rec.get("composition"))
                if key not in vs_a:
                    missing.append(f"{variant}/{sid}: no metric for arm {arm} "
                                   f"composition {rec.get('composition')}")
                    continue
                values.append(vs_a[key]["lpips"])
            if values:
                terms[arm] = _mean(values)
        if len(terms) < len(required_arms):
            continue
        result[variant][sid] = {
            "excess": (terms["D"] - terms["C"]) - terms["B"],
            "d": terms["D"],
            "c": terms["C"],
            "b": terms["B"],
            "n_compositions": len(arms["D"]),
        }
    if missing:
        raise ValueError("missing pairs:\n  " + "\n  ".join(missing))
    return dict(result)


def bootstrap_ci_clustered(values, clusters, stat=median, n_boot=2000,
                           seed=0, alpha=0.05):
    """Percentile bootstrap CI for `stat`, resampling clusters (prompts) with
    replacement. All values of a sampled cluster enter together (with
    repetition), which preserves within-prompt correlation.

    Returns {"point": float, "lo": float, "hi": float, "n_boot": int}.
    """
    values = list(values)
    clusters = list(clusters)
    if len(values) != len(clusters):
        raise ValueError("values and clusters must have the same length")
    if not values:
        raise ValueError("bootstrap of empty sequence")
    by_cluster = defaultdict(list)
    for v, c in zip(values, clusters):
        by_cluster[c].append(v)
    cluster_ids = sorted(by_cluster)
    point = stat(values)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(len(cluster_ids), size=len(cluster_ids), replace=True)
        resampled = []
        for idx in sampled:
            resampled.extend(by_cluster[cluster_ids[idx]])
        boots[b] = stat(resampled)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "lo": float(lo), "hi": float(hi),
            "n_boot": int(n_boot)}


def disagreement_rate(lines, arm="D"):
    """Fraction of eligible shadow-logged row decisions that disagree with the
    batch decision: below_i != batch_decision. This is the SHADOW (in-batch
    trajectory) rate: per-row diffs inside the batched run. The
    stop gate uses actual_disagreement instead.

    Returns {"total": int, "disagreements": int, "rate": float | None}.
    rate is None when no shadow records exist (gate cannot be evaluated).
    """
    total = 0
    disagreements = 0
    for line in lines:
        if line.get("arm") != arm:
            continue
        for entry in (line.get("shadow") or []):
            below = entry.get("below_i")
            batch = entry.get("batch_decision")
            if below is None or batch is None:
                continue
            total += 1
            if bool(below) != bool(batch):
                disagreements += 1
    return {"total": total, "disagreements": disagreements,
            "rate": (disagreements / total) if total else None}


def actual_disagreement(lines, arm_d="D", arm_c="C"):
    """ACTUAL decision disagreement: XOR of the D vs C
    skipped-step schedules over eligible (non-warmup) steps --
    flips / (rows * (steps - warmup)), where rows are the D rows (one per
    sample x composition).

    Unlike the shadow rate (per-row diffs inside the batched trajectory),
    this compares what the shared batch decision ACTUALLY did against the
    independent per-request decision; the stop gate uses this rate.

    Returns {"evaluated", "rows", "flips", "denominator", "rate",
    "per_sample"}; evaluated is False when no D or C rows exist."""
    d_rows = [l for l in lines if l.get("arm") == arm_d]
    c_rows = {(l.get("variant"), l.get("sample_id")): l
              for l in lines if l.get("arm") == arm_c}
    result = {"evaluated": False, "rows": 0, "flips": 0, "denominator": 0,
              "rate": None, "per_sample": {}}
    if not d_rows or not c_rows:
        return result
    per_sample = defaultdict(lambda: {"flips": 0, "rows": 0, "denominator": 0})
    total_flips = total_den = n_rows = 0
    for l in d_rows:
        c = c_rows.get((l.get("variant"), l.get("sample_id")))
        if c is None:
            continue
        num_steps = l.get("num_steps")
        if num_steps is None:
            num_steps = c.get("num_steps")
        warmup = l.get("max_warmup_steps")
        if warmup is None:
            warmup = c.get("max_warmup_steps")
        if num_steps is None or warmup is None:
            continue
        num_steps, warmup = int(num_steps), int(warmup)
        den = num_steps - warmup
        if den <= 0:
            continue
        d_sk = {int(s) for s in (l.get("skipped_steps") or [])}
        c_sk = {int(s) for s in (c.get("skipped_steps") or [])}
        flips = sum(1 for s in range(warmup, num_steps)
                    if (s in d_sk) != (s in c_sk))
        n_rows += 1
        total_flips += flips
        total_den += den
        agg = per_sample[f"{l.get('variant')}/{l.get('sample_id')}"]
        agg["flips"] += flips
        agg["rows"] += 1
        agg["denominator"] += den
    for agg in per_sample.values():
        agg["rate"] = (agg["flips"] / agg["denominator"]) if agg["denominator"] else None
    result.update({
        "evaluated": n_rows > 0,
        "rows": n_rows,
        "flips": total_flips,
        "denominator": total_den,
        "rate": (total_flips / total_den) if total_den else None,
        "per_sample": dict(per_sample),
    })
    return result


def peer_dependence(lines, arm="D"):
    """Peer dependence: the number of samples whose D skip
    schedule DIFFERS across compositions -- i.e. the shared decision depended
    on which peers were batched together.

    Returns {variant: {"n_samples", "n_differing", "samples"}}."""
    by_sample = defaultdict(dict)
    for l in lines:
        if l.get("arm") != arm:
            continue
        skipped = tuple(sorted(int(s) for s in (l.get("skipped_steps") or [])))
        by_sample[(l.get("variant"), l.get("sample_id"))][l.get("composition")] = skipped
    per_variant = defaultdict(dict)
    for (variant, sid), comps in by_sample.items():
        per_variant[variant][sid] = comps
    out = {}
    for variant, sids in per_variant.items():
        differing = sorted(sid for sid, comps in sids.items()
                           if len(set(comps.values())) > 1)
        out[variant] = {"n_samples": len(sids), "n_differing": len(differing),
                        "samples": differing}
    return out


def direct_drift(f_vs_c, lines):
    """Direct drift: LPIPS(F_{i,c}, C_i) for every
    (sample, composition) -- both B=1 runs, so this isolates the shared
    decision's effect from batching numerical drift. Summaries are computed
    for CHANGED-schedule pairs (D skipped != C skipped): median, p90, max
    and counts above 0.01 / 0.05, for both the full-image and the tiled
    (local) metric.

    Returns {variant: {"n_pairs", "n_changed", "per_pair", "all", "changed",
    "all_tiled", "changed_tiled"}}; a summary is None when it has no values.
    """
    d_sk, c_sk = {}, {}
    for l in lines:
        if l.get("arm") == "D":
            d_sk[(l.get("variant"), l.get("sample_id"),
                  l.get("composition"))] = {
                int(s) for s in (l.get("skipped_steps") or [])}
        elif l.get("arm") == "C":
            c_sk[(l.get("variant"), l.get("sample_id"))] = {
                int(s) for s in (l.get("skipped_steps") or [])}

    def summ(vals):
        vals = list(vals)
        if not vals:
            return None
        return {"n": len(vals), "median": median(vals),
                "p90": percentile(vals, 90), "max": max(vals),
                "n_gt_001": sum(1 for v in vals
                                if v > DRIFT_COUNT_THRESHOLDS[0]),
                "n_gt_005": sum(1 for v in vals
                                if v > DRIFT_COUNT_THRESHOLDS[1])}

    per_variant = defaultdict(dict)
    for (variant, sid, comp), m in sorted(f_vs_c.items()):
        changed = None
        if (variant, sid, comp) in d_sk and (variant, sid) in c_sk:
            changed = d_sk[(variant, sid, comp)] != c_sk[(variant, sid)]
        per_variant[variant][(sid, comp)] = {
            "lpips": m["lpips"],
            "tiled_lpips": m.get("tiled_lpips"),
            "changed": changed,
        }
    out = {}
    for variant, pairs in per_variant.items():
        out[variant] = {
            "n_pairs": len(pairs),
            "n_changed": sum(1 for p in pairs.values() if p["changed"]),
            "per_pair": {f"{sid}/c{comp}": p
                         for (sid, comp), p in sorted(pairs.items())},
            "all": summ(p["lpips"] for p in pairs.values()),
            "changed": summ(p["lpips"] for p in pairs.values() if p["changed"]),
            "all_tiled": summ(p["tiled_lpips"] for p in pairs.values()
                              if p["tiled_lpips"] is not None),
            "changed_tiled": summ(p["tiled_lpips"] for p in pairs.values()
                                  if p["changed"] and p["tiled_lpips"] is not None),
        }
    return out


def wall_time_per_sample(lines, arm):
    """Mean amortized wall time per sample: mean(wall_time_sec / batch_size)."""
    values = [l["wall_time_sec"] / l["batch_size"] for l in lines
              if l.get("arm") == arm and l.get("batch_size")]
    if not values:
        return None
    return _mean(values)


def replay_check(r_vs_c):
    """Replay faithfulness check: arm R replays each C sample's
    own skip schedule as a static mask at B=1; the outputs must match.

    `r_vs_c` maps (variant, sample_id) -> {"lpips", "psnr"}. Returns None when
    empty, else {"max_lpips_r_vs_c", "threshold", "passed", "per_sample"}."""
    if not r_vs_c:
        return None
    per_sample = {f"{v}/{sid}": m["lpips"]
                  for (v, sid), m in sorted(r_vs_c.items())}
    max_lp = max(m["lpips"] for m in r_vs_c.values())
    return {
        "max_lpips_r_vs_c": max_lp,
        "threshold": REPLAY_MAX_LPIPS,
        "passed": bool(max_lp <= REPLAY_MAX_LPIPS),
        "per_sample": per_sample,
    }


def e_vs_c(vs_a, index, variant_lines):
    """E-vs-C comparison: median of the SIGNED paired difference
    LPIPS(E_i,A_i) - LPIPS(C_i,A_i), plus the mean computed-step counts of
    arms E and D (signed comparison; no wall-time gate).

    Returns None when arm E is absent. Raises ValueError on missing E/C pairs
    for samples that have E.
    """
    diffs = []
    missing = []
    for (variant, sid), arms in sorted(index.items()):
        if "E" not in arms:
            continue
        ok = True
        e_key = (variant, sid, "E", arms["E"][0].get("composition"))
        if e_key not in vs_a:
            missing.append(f"{variant}/{sid}: no metric for arm E")
            ok = False
        c_records = arms.get("C") or []
        c_key = ((variant, sid, "C", c_records[0].get("composition"))
                 if c_records else None)
        if c_key is None or c_key not in vs_a:
            missing.append(f"{variant}/{sid}: no metric for arm C")
            ok = False
        if not ok:
            continue
        diffs.append(vs_a[e_key]["lpips"] - vs_a[c_key]["lpips"])
    if missing:
        raise ValueError("missing pairs:\n  " + "\n  ".join(missing))
    if not diffs:
        return None
    e_steps = [l["steps_computed"] for l in variant_lines if l.get("arm") == "E"]
    d_steps = [l["steps_computed"] for l in variant_lines if l.get("arm") == "D"]
    return {
        "median_signed_diff": median(diffs),
        "mean_steps_e": _mean(e_steps) if e_steps else None,
        "mean_steps_d": _mean(d_steps) if d_steps else None,
        "n": len(diffs),
    }


def e_vs_d0(vs_a, index):
    """Matched static comparison: LPIPS(E_i,A_i) -
    LPIPS(D_{i,0},A_i) -- both batched with the composition-0 grouping, so
    batching numerical drift cancels and only the schedule differs (static
    mask vs the shared dynamic decision).

    Returns {variant: {"per_sample", "median", "mean", "n"}}. Raises
    ValueError when a sample has exactly one of arm E / arm D composition 0
    or a needed metric is missing."""
    per_variant = defaultdict(dict)
    missing = []
    for (variant, sid), arms in sorted(index.items()):
        e_records = arms.get("E") or []
        d0_records = [r for r in (arms.get("D") or [])
                      if r.get("composition") == 0]
        if not e_records and not d0_records:
            continue
        if not e_records or not d0_records:
            missing.append(f"{variant}/{sid}: need both arm E and arm D "
                           f"composition 0 for the matched static comparison")
            continue
        e_key = (variant, sid, "E", e_records[0].get("composition"))
        d_key = (variant, sid, "D", 0)
        if e_key not in vs_a or d_key not in vs_a:
            missing.append(f"{variant}/{sid}: no metric for arm E or arm D "
                           f"composition 0")
            continue
        per_variant[variant][sid] = vs_a[e_key]["lpips"] - vs_a[d_key]["lpips"]
    if missing:
        raise ValueError("missing pairs:\n  " + "\n  ".join(missing))
    out = {}
    for variant, diffs in per_variant.items():
        vals = list(diffs.values())
        out[variant] = {"per_sample": dict(sorted(diffs.items())),
                        "median": median(vals), "mean": _mean(vals),
                        "n": len(vals)}
    return out


def evaluate_gates(harm_median, actual_dis, e_c):
    """The two predeclared STOP gates.

    Gate 1 uses the ACTUAL disagreement (D vs C skipped-step XOR over
    eligible non-warmup steps), not the in-batch shadow rate; the old
    shadow-based verdict is reported separately by build_report. A gate
    whose inputs are missing is "not evaluated" (evaluated=False) -- never
    silently passed or failed.

    Each gate: {"name", "evaluated", "passed", "detail"}."""
    if (harm_median is None or actual_dis is None
            or not actual_dis.get("evaluated", True)
            or actual_dis.get("rate") is None):
        gate1 = {
            "name": "shared decision is harmless (primary harm)",
            "evaluated": False,
            "passed": False,
            "detail": "not evaluated (primary harm or actual disagreement "
                      "unavailable)",
        }
    else:
        passed = bool(harm_median < GATE_HARM_LPIPS
                      and actual_dis["rate"] < GATE_DISAGREEMENT)
        gate1 = {
            "name": "shared decision is harmless (primary harm)",
            "evaluated": True,
            "passed": passed,
            "detail": (f"median harm LPIPS={harm_median:.6f} "
                       f"(< {GATE_HARM_LPIPS}) AND actual disagreement="
                       f"{actual_dis['rate']:.4%} (< {GATE_DISAGREEMENT})"),
        }
    if (e_c is None or e_c.get("mean_steps_e") is None
            or e_c.get("mean_steps_d") is None):
        gate2 = {"name": "static schedule matches independent decisions",
                 "evaluated": False, "passed": False,
                 "detail": "not evaluated (arm E or computed-step counts missing)"}
    else:
        passed = bool(e_c["median_signed_diff"] <= GATE_E_C_LPIPS
                      and e_c["mean_steps_e"] <= e_c["mean_steps_d"])
        gate2 = {
            "name": "static schedule matches independent decisions",
            "evaluated": True,
            "passed": passed,
            "detail": (f"median signed LPIPS(E,A)-LPIPS(C,A)="
                       f"{e_c['median_signed_diff']:.6f} (<= {GATE_E_C_LPIPS}) "
                       f"AND mean computed steps E={e_c['mean_steps_e']:.2f} "
                       f"<= D={e_c['mean_steps_d']:.2f}"),
        }
    return [gate1, gate2]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def build_report(results_dir, lines, metrics, n_boot=2000, seed=0,
                 allow_missing=()):
    """Assemble the report dict. Every section is guarded by the arms it
    needs: when an arm is absent (only possible under --allow-missing-arms,
    which main() validates), the section is marked "not evaluated" with the
    reason -- never silently dropped or zero-filled."""
    index = index_records(lines)
    vs_a = metrics["vs_a"]
    r_vs_c = metrics["r_vs_c"]
    d_vs_b = metrics["d_vs_b"]
    f_vs_c = metrics.get("f_vs_c") or {}
    allow_missing = set(allow_missing or ())
    report = {"results_dir": os.path.abspath(results_dir),
              "allow_missing_arms": sorted(allow_missing),
              "variants": {}}
    drift_all = direct_drift(f_vs_c, lines) if f_vs_c else {}
    peer_all = peer_dependence(lines)

    for variant in sorted({k[0] for k in index}):
        variant_lines = [l for l in lines if l.get("variant") == variant]
        variant_index = {k: arms for k, arms in index.items() if k[0] == variant}
        present = {l.get("arm") for l in variant_lines}
        missing_arms = sorted(a for a in REQUIRED_ARMS if a not in present)
        allowed_absent = sorted(a for a in missing_arms if a in allow_missing)

        def have(*arms):
            return all(a in present for a in arms)

        def not_evaluated(*arms):
            return {"evaluated": False,
                    "not_evaluated_because": "missing arm(s): "
                    + ", ".join(a for a in arms if a not in present)}

        sids = sorted({k[1] for k in variant_index})

        # --- primary harm + per-pair worst harm (needs A, C, F) ------------
        if have("A", "C", "F"):
            harm_all = compute_harm(vs_a, variant_index)
            harm_v = harm_all.get(variant, {})
            h_sids = sorted(harm_v)
            harms = [harm_v[sid]["harm"] for sid in h_sids]
            clusters = [sid.rsplit("-s", 1)[0] for sid in h_sids]
            ci = bootstrap_ci_clustered(harms, clusters, n_boot=n_boot, seed=seed)
            per_comp = defaultdict(list)
            for sid in h_sids:
                for comp, v in harm_v[sid]["per_composition"].items():
                    per_comp[comp].append(v)
            primary = {
                "evaluated": True,
                "harm_median": ci["point"],
                "harm_ci95": [ci["lo"], ci["hi"]],
                "harm_mean": _mean(harms),
                "harm_p90": percentile(harms, 90),
                "harm_max": max(harms),
                "harm_per_sample": {sid: harm_v[sid]["harm"] for sid in h_sids},
                "harm_per_composition_median": {
                    str(c): median(v) for c, v in sorted(per_comp.items())},
                "mean_lpips_f_vs_a": _mean(harm_v[sid]["f"] for sid in h_sids),
                "mean_lpips_c_vs_a": _mean(harm_v[sid]["c"] for sid in h_sids),
            }
            harm_pairs_global = summarize_pairs(harm_pairs(harm_v))
            harm_pairs_tiled = summarize_pairs(
                tiled_harm_pairs(vs_a, variant_index))
        else:
            primary = not_evaluated("A", "C", "F")
            harm_pairs_global = None
            harm_pairs_tiled = None

        # --- secondary: excess + raw terms (needs A, B, C, D) --------------
        if have("A", "B", "C", "D"):
            excess_all = compute_excess(vs_a, variant_index)
            excess = excess_all.get(variant, {})
            ex_sids = sorted(excess)
            ex_values = [excess[sid]["excess"] for sid in ex_sids]
            ex_clusters = [sid.rsplit("-s", 1)[0] for sid in ex_sids]
            ex_ci = bootstrap_ci_clustered(ex_values, ex_clusters,
                                          n_boot=n_boot, seed=seed)

            def arm_lpips_vs_a(arm):
                """Per-sample mean over compositions, then list over samples."""
                per_sample = defaultdict(list)
                for (v, sid, a, comp), m in vs_a.items():
                    if v == variant and a == arm:
                        per_sample[sid].append(m["lpips"])
                return [_mean(v) for sid, v in sorted(per_sample.items())]

            def arm_mean(arm):
                vals = arm_lpips_vs_a(arm)
                return _mean(vals) if vals else None

            def arm_median(arm):
                vals = arm_lpips_vs_a(arm)
                return median(vals) if vals else None

            d_vs_b_vals = defaultdict(list)
            for (v, sid, comp), m in d_vs_b.items():
                if v == variant:
                    d_vs_b_vals[sid].append(m["lpips"])
            psnr = defaultdict(list)
            for (v, sid, arm, comp), m in vs_a.items():
                if v == variant and arm != "A":
                    psnr[arm].append(m["psnr"])
            dbv = [_mean(v) for v in d_vs_b_vals.values()]
            secondary = {
                "evaluated": True,
                "excess_median": ex_ci["point"],
                "excess_ci95": [ex_ci["lo"], ex_ci["hi"]],
                "excess_per_sample": {sid: excess[sid]["excess"]
                                      for sid in ex_sids},
                "mean_lpips_d_vs_a": arm_mean("D"),
                "mean_lpips_c_vs_a": arm_mean("C"),
                "mean_lpips_b_vs_a": arm_mean("B"),
                "mean_lpips_f_vs_a": arm_mean("F"),
                "median_lpips_d_vs_a": arm_median("D"),
                "median_lpips_c_vs_a": arm_median("C"),
                "median_lpips_b_vs_a": arm_median("B"),
                "mean_lpips_d_vs_b": _mean(dbv) if dbv else None,
                "mean_psnr_vs_a": {arm: _mean(v) for arm, v in sorted(psnr.items())},
            }
        else:
            secondary = not_evaluated("A", "B", "C", "D")

        # --- replay check (needs R, C) --------------------------------------
        rc = {k: m for k, m in r_vs_c.items() if k[0] == variant}
        replay = replay_check(rc)
        if replay is None and "R" in missing_arms:
            replay = {"evaluated": False,
                      "not_evaluated_because": "arm R absent"
                      + (" (allowed missing)" if "R" in allow_missing else "")}

        # --- disagreement: actual (gate) + shadow (in-batch trajectory) -----
        dis = disagreement_rate(variant_lines)
        if have("C", "D"):
            actual = actual_disagreement(variant_lines)
        else:
            actual = {"evaluated": False, "rows": 0, "flips": 0,
                      "denominator": 0, "rate": None, "per_sample": {},
                      "not_evaluated_because": "missing arm(s): "
                      + ", ".join(a for a in ("C", "D") if a not in present)}
        peer = peer_all.get(variant) if "D" in present else None
        drift = drift_all.get(variant) if have("C", "F") else None

        # --- E vs C (needs E, C) + matched static E vs D(c0) (needs E, D) ---
        e_c = e_vs_c(vs_a, variant_index, variant_lines) if have("E", "C") else None
        e_d0 = (e_vs_d0(vs_a, variant_index).get(variant)
                if have("E", "D") else None)

        # --- gates: gate 1 uses the ACTUAL disagreement ---------------------
        harm_median = primary.get("harm_median")
        actual_for_gate = actual if actual.get("evaluated") else None
        gates = evaluate_gates(harm_median, actual_for_gate, e_c)
        # the OLD shadow-based gate-1 verdict, reported separately (superseded)
        shadow_verdict = None
        if harm_median is not None and dis.get("rate") is not None:
            shadow_verdict = {
                "passed": bool(harm_median < GATE_HARM_LPIPS
                               and dis["rate"] < GATE_DISAGREEMENT),
                "detail": (f"median harm LPIPS={harm_median:.6f} AND shadow "
                           f"(in-batch trajectory) rate={dis['rate']:.4%}"),
            }

        report["variants"][variant] = {
            "n_samples": len(sids),
            "present_arms": sorted(present),
            "missing_arms": missing_arms,
            "allowed_missing_arms": allowed_absent,
            "primary_harm": primary,
            "harm_pairs": harm_pairs_global,
            "harm_pairs_tiled": harm_pairs_tiled,
            "secondary": secondary,
            "replay_check": replay,
            "disagreement": dis,  # shadow (in-batch trajectory)
            "actual_disagreement": actual,
            "peer_dependence": peer,
            "direct_drift": drift,
            "e_vs_c": e_c,
            "e_vs_d0": e_d0,
            "wall_time_sec_per_sample": {
                arm: wall_time_per_sample(variant_lines, arm)
                for arm in ("C", "D", "E", "F", "R")},
            "gates": gates,
            "shadow_gate_verdict": shadow_verdict,
        }
    return report


def print_report(report):
    def fmt(v, spec=".6f"):
        return "n/a" if v is None else format(v, spec)

    for variant, r in sorted(report["variants"].items()):
        print(f"== variant {variant} ({r['n_samples']} samples) ==")
        if r.get("allowed_missing_arms"):
            print(f"  allowed-missing arms absent: "
                  f"{', '.join(r['allowed_missing_arms'])} (sections needing "
                  f"them are 'not evaluated')")
        p = r["primary_harm"]
        if p.get("evaluated", False):
            print(f"  PRIMARY harm (F-C, B=1): median {p['harm_median']:.6f} "
                  f"95% CI [{p['harm_ci95'][0]:.6f}, {p['harm_ci95'][1]:.6f}] "
                  f"(clustered by prompt), mean {p['harm_mean']:.6f}, "
                  f"p90 {p['harm_p90']:.6f}, max {p['harm_max']:.6f}")
            print(f"  harm per composition (median): " + ", ".join(
                f"c{c}={v:.6f}" for c, v in p["harm_per_composition_median"].items()))
            print(f"  raw terms vs A: mean LPIPS F={p['mean_lpips_f_vs_a']:.6f} "
                  f"C={p['mean_lpips_c_vs_a']:.6f}")
        else:
            print(f"  PRIMARY harm: not evaluated "
                  f"({p.get('not_evaluated_because', 'n/a')})")
        hp = r.get("harm_pairs")
        if hp and hp.get("worst_pair"):
            w = hp["worst_pair"]
            print(f"  worst pair harm (per sample x composition): "
                  f"{w['harm']:.6f} at {w['pair']} "
                  f"(p90 {fmt(hp['p90'])}, max {fmt(hp['max'])})")
        hpt = r.get("harm_pairs_tiled")
        if hpt and hpt.get("worst_pair"):
            w = hpt["worst_pair"]
            print(f"  worst pair harm, tiled 4x4 local metric: "
                  f"{w['harm']:.6f} at {w['pair']}")
        s = r["secondary"]
        if s.get("evaluated", False):
            print(f"  secondary excess (D-C-B): median {s['excess_median']:.6f} "
                  f"95% CI [{s['excess_ci95'][0]:.6f}, {s['excess_ci95'][1]:.6f}]")
            print(f"  secondary raw vs A: mean LPIPS D={fmt(s['mean_lpips_d_vs_a'])} "
                  f"C={fmt(s['mean_lpips_c_vs_a'])} B={fmt(s['mean_lpips_b_vs_a'])} "
                  f"F={fmt(s['mean_lpips_f_vs_a'])} | mean LPIPS D vs B="
                  f"{fmt(s['mean_lpips_d_vs_b'])}")
            print(f"  mean PSNR vs A (capped at {PSNR_CAP:.0f}): " + ", ".join(
                f"{arm}={v:.2f}dB" for arm, v in s["mean_psnr_vs_a"].items()))
        else:
            print(f"  secondary excess: not evaluated "
                  f"({s.get('not_evaluated_because', 'n/a')})")
        rc = r["replay_check"]
        if rc is None:
            print("  replay check: n/a (no arm R records)")
        elif not rc.get("evaluated", True):
            print(f"  replay check: not evaluated "
                  f"({rc.get('not_evaluated_because', 'n/a')})")
        else:
            verdict = "PASS" if rc["passed"] else "FAIL"
            print(f"  replay check [{verdict}]: max LPIPS(R,C)="
                  f"{rc['max_lpips_r_vs_c']:.6f} (<= {rc['threshold']})")
        ad = r["actual_disagreement"]
        if ad.get("evaluated"):
            print(f"  actual disagreement (D vs C skipped steps, eligible "
                  f"non-warmup steps): {ad['rate']:.4%} "
                  f"({ad['flips']}/{ad['denominator']} row-steps over "
                  f"{ad['rows']} D rows)")
        else:
            print(f"  actual disagreement: not evaluated "
                  f"({ad.get('not_evaluated_because', 'n/a')})")
        dis = r["disagreement"]
        rate = "n/a (no shadow records)" if dis["rate"] is None else f"{dis['rate']:.4%}"
        print(f"  disagreement rate (shadow, in-batch trajectory): {rate} "
              f"({dis['disagreements']}/{dis['total']} row-decisions)")
        pd_ = r.get("peer_dependence")
        if pd_:
            print(f"  peer dependence: {pd_['n_differing']}/{pd_['n_samples']} "
                  f"samples change schedule across compositions")
        dd = r.get("direct_drift")
        if dd:
            ch = dd.get("changed")
            if ch:
                print(f"  direct drift LPIPS(F,C) changed-schedule pairs "
                      f"(n={ch['n']}): median {ch['median']:.6f}, "
                      f"p90 {ch['p90']:.6f}, max {ch['max']:.6f}, "
                      f">0.01: {ch['n_gt_001']}, >0.05: {ch['n_gt_005']}")
            cht = dd.get("changed_tiled")
            if cht:
                print(f"  direct drift tiled 4x4 changed pairs (n={cht['n']}): "
                      f"median {cht['median']:.6f}, p90 {cht['p90']:.6f}, "
                      f"max {cht['max']:.6f}, >0.01: {cht['n_gt_001']}, "
                      f">0.05: {cht['n_gt_005']}")
        ed0 = r.get("e_vs_d0")
        if ed0:
            print(f"  matched static E vs D(c0): median signed "
                  f"dLPIPS={ed0['median']:.6f} (n={ed0['n']}, both batched "
                  f"composition 0)")
        if r["e_vs_c"] is not None:
            e_c = r["e_vs_c"]
            print(f"  E vs C: median signed dLPIPS={e_c['median_signed_diff']:.6f} "
                  f"(n={e_c['n']}), mean computed steps "
                  f"E={fmt(e_c['mean_steps_e'], '.2f')} "
                  f"D={fmt(e_c['mean_steps_d'], '.2f')}")
        w = r["wall_time_sec_per_sample"]
        print(f"  wall time s/sample: " + ", ".join(
            f"{arm}={v:.3f}" if v is not None else f"{arm}=n/a"
            for arm, v in sorted(w.items())))
        for gate in r["gates"]:
            if not gate.get("evaluated", True):
                verdict = "not evaluated"
            else:
                verdict = "STOP" if gate["passed"] else "continue"
            print(f"  gate [{verdict}] {gate['name']}: {gate['detail']}")
        sv = r.get("shadow_gate_verdict")
        if sv is not None:
            verdict = "STOP" if sv["passed"] else "continue"
            print(f"  shadow-based gate verdict (superseded by actual "
                  f"disagreement): [{verdict}] {sv['detail']}")
        print()


def build_markdown_report(report, lines, top_k=GALLERY_TOP_K):
    """Short markdown report: one table per variant covering
    every metric, plus the worst-case gallery (top K pairs by per-pair harm)
    with links to the A/C/F PNGs. Written next to report.json as report.md."""
    index = index_records(lines)
    out = ["# Bench analysis report", ""]
    if report.get("allow_missing_arms"):
        out.append("Allowed-missing arms: "
                   + ", ".join(report["allow_missing_arms"])
                   + ". Sections needing an absent arm are marked *not "
                     "evaluated* (never silently dropped).")
        out.append("")
    for variant, r in sorted(report["variants"].items()):
        out.append(f"## Variant `{variant}` ({r['n_samples']} samples)")
        out.append("")
        if r.get("allowed_missing_arms"):
            out.append("Absent arms (allowed missing): "
                       + ", ".join(r["allowed_missing_arms"]))
            out.append("")
        rows = []

        def row(metric, value):
            rows.append(f"| {metric} | {value} |")

        def fmt(v, spec=".6f"):
            return "n/a" if v is None else format(v, spec)

        p = r.get("primary_harm") or {}
        if p.get("evaluated", False):
            row("primary harm median [95% CI]",
                f"{p['harm_median']:.6f} [{p['harm_ci95'][0]:.6f}, "
                f"{p['harm_ci95'][1]:.6f}]")
            row("primary harm mean / p90 / max",
                f"{p['harm_mean']:.6f} / {p['harm_p90']:.6f} / {p['harm_max']:.6f}")
            row("harm per composition (median)",
                ", ".join(f"c{c}={v:.6f}"
                          for c, v in p["harm_per_composition_median"].items()))
        else:
            row("primary harm",
                f"*not evaluated* ({p.get('not_evaluated_because', 'n/a')})")
        hp = r.get("harm_pairs")
        if hp and hp.get("worst_pair"):
            w = hp["worst_pair"]
            row("worst pair harm (sample x composition)",
                f"{w['harm']:.6f} at `{w['pair']}` "
                f"(p90 {fmt(hp['p90'])}, max {fmt(hp['max'])})")
        hpt = r.get("harm_pairs_tiled")
        if hpt and hpt.get("worst_pair"):
            w = hpt["worst_pair"]
            row("worst pair harm, tiled 4x4 (local)",
                f"{w['harm']:.6f} at `{w['pair']}`")
        ad = r.get("actual_disagreement") or {}
        if ad.get("evaluated"):
            row("actual disagreement (D vs C skipped steps)",
                f"{ad['rate']:.4%} ({ad['flips']}/{ad['denominator']} eligible "
                f"row-steps, {ad['rows']} rows)")
        else:
            row("actual disagreement", "*not evaluated*")
        dis = r.get("disagreement") or {}
        if dis.get("rate") is not None:
            row("shadow (in-batch trajectory) disagreement",
                f"{dis['rate']:.4%} ({dis['disagreements']}/{dis['total']} "
                f"row-decisions)")
        else:
            row("shadow (in-batch trajectory) disagreement",
                "n/a (no shadow records)")
        pd_ = r.get("peer_dependence")
        if pd_:
            row("peer dependence (schedule differs across compositions)",
                f"{pd_['n_differing']} of {pd_['n_samples']} samples")
        dd = r.get("direct_drift")
        if dd:
            ch = dd.get("changed")
            if ch:
                row("direct drift LPIPS(F,C), changed pairs: median / p90 / max",
                    f"{ch['median']:.6f} / {ch['p90']:.6f} / {ch['max']:.6f} "
                    f"(n={ch['n']})")
                row("direct drift changed pairs >0.01 / >0.05",
                    f"{ch['n_gt_001']} / {ch['n_gt_005']}")
            cht = dd.get("changed_tiled")
            if cht:
                row("direct drift tiled 4x4, changed pairs: median / p90 / max",
                    f"{cht['median']:.6f} / {cht['p90']:.6f} / {cht['max']:.6f} "
                    f"(n={cht['n']})")
                row("direct drift tiled changed pairs >0.01 / >0.05",
                    f"{cht['n_gt_001']} / {cht['n_gt_005']}")
        ed0 = r.get("e_vs_d0")
        if ed0:
            row("matched static LPIPS(E,A)-LPIPS(D_c0,A), median signed",
                f"{ed0['median']:.6f} (n={ed0['n']})")
        ec = r.get("e_vs_c")
        if ec:
            row("E vs C median signed dLPIPS",
                f"{ec['median_signed_diff']:.6f} (n={ec['n']}); mean computed "
                f"steps E={fmt(ec.get('mean_steps_e'), '.2f')} "
                f"D={fmt(ec.get('mean_steps_d'), '.2f')}")
        s = r.get("secondary") or {}
        if s.get("evaluated", False):
            row("secondary excess (D-C-B) median [95% CI]",
                f"{s['excess_median']:.6f} [{s['excess_ci95'][0]:.6f}, "
                f"{s['excess_ci95'][1]:.6f}]")
        rc_ = r.get("replay_check")
        if rc_ and rc_.get("evaluated", True):
            row("replay check max LPIPS(R,C)",
                f"{rc_['max_lpips_r_vs_c']:.6f} (<= {rc_['threshold']}) - "
                f"{'PASS' if rc_['passed'] else 'FAIL'}")
        elif rc_:
            row("replay check",
                f"*not evaluated* ({rc_.get('not_evaluated_because', 'n/a')})")
        else:
            row("replay check", "n/a (no arm R records)")
        for g in r.get("gates") or []:
            if not g.get("evaluated", True):
                verdict = "not evaluated"
            else:
                verdict = "STOP" if g["passed"] else "continue"
            row(f"gate: {g['name']}", f"{verdict} - {g['detail']}")
        sv = r.get("shadow_gate_verdict")
        if sv:
            row("shadow-based gate verdict (superseded)",
                f"{'STOP' if sv['passed'] else 'continue'} - {sv['detail']}")
        if rows:
            out.append("| metric | value |")
            out.append("| --- | --- |")
            out.extend(rows)
            out.append("")
        # worst-case gallery: top K pairs by per-pair harm
        pairs = (hp or {}).get("per_pair") or {}
        if pairs:
            out.append(f"### Worst-case gallery (top {top_k} pairs by harm)")
            out.append("")
            for name, value in sorted(pairs.items(),
                                      key=lambda kv: (-kv[1], kv[0]))[:top_k]:
                sid, _, comp = name.rpartition("/c")
                arms = index.get((variant, sid)) or {}

                def img(arm, want_comp):
                    for rec in arms.get(arm) or []:
                        if rec.get("composition") == want_comp:
                            return rec.get("image")
                    return None

                try:
                    comp_key = int(comp)
                except ValueError:
                    comp_key = comp
                c_comp = None
                for rec in arms.get("C") or []:
                    c_comp = rec.get("composition")
                links = []
                for arm, want in (("A", None), ("C", c_comp), ("F", comp_key)):
                    path = img(arm, want)
                    if path:
                        links.append(f"![{arm}]({path})")
                out.append(f"- `{name}` harm={value:.6f} " + " ".join(links))
            out.append("")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", required=True,
                   help="results dir with manifest.jsonl, png/ and run_config.json")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write report JSON here")
    p.add_argument("--allow-missing-arms", default="",
                   help="comma-separated arms that may be entirely absent "
                        "(e.g. B,R,E for a threshold sweep that skips arms). "
                        "Listed in the report; sections and gates needing "
                        "them say 'not evaluated'. Arm A is never allowed.")
    args = p.parse_args(argv)

    allow_missing = {a.strip().upper()
                     for a in args.allow_missing_arms.split(",") if a.strip()}
    bad = allow_missing - set(REQUIRED_ARMS)
    if bad:
        raise SystemExit(f"unknown arms in --allow-missing-arms: {sorted(bad)}; "
                         f"choose from {REQUIRED_ARMS}")
    if "A" in allow_missing:
        raise SystemExit("arm A is the LPIPS reference and can never be "
                         "allowed missing")

    manifest_path = os.path.join(args.results, "manifest.jsonl")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"no manifest at {manifest_path}")
    lines, dropped_tail = common.load_manifest(manifest_path)
    if dropped_tail:
        print("warning: dropped a truncated final manifest line "
              "(crash mid-write)", file=sys.stderr)

    # the expected sample matrix comes from prompts.json x the
    # run_config seeds, with the prompts hash verified -- never from whatever
    # happens to be in the manifest.
    rc_path = os.path.join(args.results, "run_config.json")
    if not os.path.exists(rc_path):
        raise SystemExit(
            f"no run_config.json at {rc_path}; the expected sample matrix is "
            "derived from prompts.json x run_config seeds")
    with open(rc_path, "r", encoding="utf-8") as f:
        run_config = json.load(f)
    prompts_file = common.prompts_path()
    try:
        check_prompts_hash(run_config, prompts_file)
        prompts = common.load_prompts(prompts_file)
        expected_ids = expected_sample_ids(run_config, prompts)
    except ValueError as e:
        raise SystemExit(str(e))
    n_compositions = int(run_config.get("compositions")
                         or common.DEFAULT_COMPOSITIONS)
    steps = run_config.get("steps")
    warmup = run_config.get("max_warmup_steps")
    if steps is None or warmup is None:
        raise SystemExit(
            "run_config.json lacks steps/max_warmup_steps; cannot verify the "
            "derived arms' schedules")

    errors = validate_full_matrix(lines, n_compositions, expected_ids,
                                  allow_missing=allow_missing)
    errors += verify_derived_schedules(
        lines, steps=int(steps), warmup=int(warmup),
        expected_sample_ids=expected_ids, allow_missing=allow_missing)
    if errors:
        raise SystemExit(
            "invalid results matrix; every arm, sample and composition is "
            "required (except arms listed in --allow-missing-arms, which may "
            "be entirely absent) and the derived (E/F/R) schedules must match "
            "their current sources:\n  " + "\n  ".join(errors))

    metrics = compute_all_metrics(args.results, lines)
    report = build_report(args.results, lines, metrics,
                          n_boot=args.bootstrap, seed=args.seed,
                          allow_missing=allow_missing)
    print_report(report)
    out = args.out or os.path.join(args.results, "report.json")
    with open(out, "w", encoding="utf-8") as f:
        # allow_nan=False: no inf/NaN may appear in the JSON output
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"report written to {out}")
    md_out = os.path.join(args.results, "report.md")
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(build_markdown_report(report, lines))
    print(f"markdown report written to {md_out}")

    failed = [v for v, r in sorted(report["variants"].items())
              if r["replay_check"] is not None
              and r["replay_check"].get("evaluated", True)
              and not r["replay_check"]["passed"]]
    if failed:
        raise SystemExit(
            f"FAIL: replay check failed for variant(s) {failed}: max "
            f"LPIPS(R,C) > {REPLAY_MAX_LPIPS}; the static mask did not "
            f"reproduce the dynamic schedule, so arm F harm values are not "
            f"trustworthy")


if __name__ == "__main__":
    main()
