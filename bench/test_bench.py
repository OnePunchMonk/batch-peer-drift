#!/usr/bin/env python3
"""CPU tests for the stage-1 bench (stdlib unittest; no GPU, no network).

Covers:
  - the similarity shadow wrapper (returns identical values to the original;
    per-row math correct; only eligible decisions recorded; zero-denominator
    guard) using a tiny fake manager + tensors that mirror
    CachedContextManager.similarity
  - seeded per-seed permutation compositions (deterministic, distinct, valid
    partitions, no batch contains the same prompt twice)
  - adversarial peer compositions: a greedy corner case that the old greedy
    dealing failed, and the real ranking data
    (docs/results/flux-batch-decision/manifest.jsonl arm D shadow rows)
  - the static step mask (no last-step forcing, num_compute == warmup allowed)
    and its cache-dit steps_mask bin encoding
  - replay mask construction from recorded skipped steps
  - run_config.json build/compare (mismatch abort, arms exempt,
    reset_every_call recorded per SPEC.md)
  - atomic-batch resume planning, including derived-arm staleness
   
  - derived-arm schedule verification in analyze.py
  - expected sample ids from prompts.json x run_config seeds with the
    prompts hash verified, and exact full-matrix equality
  - arm E's mask requiring exactly all C samples
  - atomic manifest rewrites and truncated-final-line tolerance
   ; only an incomplete final record WITHOUT a trailing
    newline is dropped -- a newline-terminated malformed record raises
  - the resume precondition: a non-empty manifest.jsonl without
    run_config.json aborts (unknown configuration)
  - the analysis math (primary harm, secondary excess, replay check, signed
    E-vs-C, gates, full-matrix validation, missing-pair errors)
  - derived (E/F/R) rows' actual skipped_steps equaling the zeros of their
    mask/source schedule and steps_computed == num_steps - len(skipped)
  - the LoRA scale check: peft 0.17.1 scaling = requested_scale * alpha / r

Run:  python bench/test_bench.py            (or: python -m pytest bench/test_bench.py)
"""

import json
import os
import py_compile
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as common
import run_bench  # imports cleanly without torch; heavy imports live in main()
import shadow

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    torch = None
    HAVE_TORCH = False

try:
    import analyze
    HAVE_ANALYZE = True
except ImportError:
    analyze = None
    HAVE_ANALYZE = False

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))


def _samples(n_prompts=16, seeds=(0, 1)):
    return [{"sample_id": f"p{i:02d}-s{s}", "prompt_id": f"p{i:02d}", "seed": s}
            for i in range(1, n_prompts + 1) for s in seeds]


# ---------------------------------------------------------------------------
# Source files compile
# ---------------------------------------------------------------------------

class TestFilesCompile(unittest.TestCase):
    def test_all_bench_sources_compile(self):
        for name in ("bench_common.py", "shadow.py", "run_bench.py",
                     "analyze.py", "modal_app.py", "batch_check.py",
                     "test_bench.py", "test_integration.py",
                     "test_batch_check.py"):
            path = os.path.join(BENCH_DIR, name)
            py_compile.compile(path, doraise=True)


# ---------------------------------------------------------------------------
# Prompts / samples / latent seeds
# ---------------------------------------------------------------------------

class TestPrompts(unittest.TestCase):
    def test_prompts_json(self):
        prompts = common.load_prompts(common.prompts_path())
        self.assertEqual(len(prompts), 16)
        ids = [p["id"] for p in prompts]
        self.assertEqual(len(set(ids)), 16)
        categories = {p["category"] for p in prompts}
        self.assertGreaterEqual(len(categories), 10)

    def test_prompts_hash_stable(self):
        h1 = common.prompts_hash(common.prompts_path())
        h2 = common.prompts_hash(common.prompts_path())
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_build_samples(self):
        prompts = common.load_prompts(common.prompts_path())
        samples = common.build_samples(prompts, [0, 1])
        self.assertEqual(len(samples), 32)
        ids = [s["sample_id"] for s in samples]
        self.assertEqual(len(set(ids)), 32)
        self.assertEqual(ids[0], "p01-s0")
        self.assertEqual(ids[1], "p01-s1")
        for s in samples:
            self.assertTrue(s["sample_id"].endswith(f"-s{s['seed']}"))

    def test_latent_seed_unique_per_sample(self):
        # latent seed = seed*1000 + prompt index; unique per
        # sample and identical across arms (latents are built once per sample).
        self.assertEqual(common.latent_seed(0, 0), 0)
        self.assertEqual(common.latent_seed(1, 3), 1003)
        prompts = common.load_prompts(common.prompts_path())
        samples = common.build_samples(prompts, [0, 1])
        seeds = [s["latent_seed"] for s in samples]
        self.assertEqual(len(set(seeds)), len(samples))
        for s in samples:
            self.assertEqual(s["latent_seed"],
                             common.latent_seed(s["seed"], s["prompt_index"]))


# ---------------------------------------------------------------------------
# Compositions (permute prompts within each seed; no batch may
# contain the same prompt twice)
# ---------------------------------------------------------------------------

class TestCompositions(unittest.TestCase):
    def setUp(self):
        self.samples = _samples(16, (0, 1))
        self.ids = [s["sample_id"] for s in self.samples]
        self.prompt_of = {s["sample_id"]: s["prompt_id"] for s in self.samples}

    def test_deterministic(self):
        a = common.make_compositions(self.samples, 3, 4, seed=123)
        b = common.make_compositions(self.samples, 3, 4, seed=123)
        self.assertEqual(a, b)

    def test_distinct_and_valid_partitions(self):
        comps = common.make_compositions(self.samples, 3, 4, seed=123)
        self.assertEqual(len(comps), 3)
        flat = [[sid for batch in comp for sid in batch] for comp in comps]
        self.assertEqual(len({tuple(f) for f in flat}), 3)  # distinct
        for comp, f in zip(comps, flat):
            self.assertEqual(sorted(f), sorted(self.ids))  # permutation
            self.assertEqual(len(comp), 8)                  # 32 / 4
            for batch in comp:
                self.assertEqual(len(batch), 4)
                # no batch contains the same prompt twice
                prompts = [self.prompt_of[sid] for sid in batch]
                self.assertEqual(len(set(prompts)), len(prompts))

    def test_uneven_last_batch(self):
        samples = _samples(5, (0, 1))  # 10 samples
        comps = common.make_compositions(samples, 2, 4, seed=7)
        for comp in comps:
            self.assertEqual([len(b) for b in comp], [4, 4, 2])
            self.assertEqual(sorted(s for b in comp for s in b),
                             sorted(s["sample_id"] for s in samples))
            for batch in comp:
                prompts = [self.prompt_of[sid] for sid in batch]
                self.assertEqual(len(set(prompts)), len(prompts))

    def test_smoke_sizes(self):
        # 2 samples, 1 seed, batch 2: only 2 distinct permutations exist, so
        # the distinctness guarantee degrades gracefully after many attempts.
        samples = _samples(2, (0,))
        comps = common.make_compositions(samples, 3, 2, seed=1)
        self.assertEqual(len(comps), 3)
        for comp in comps:
            self.assertEqual(len(comp), 1)
            self.assertEqual(sorted(comp[0]), ["p01-s0", "p02-s0"])

    def test_impossible_no_duplicate_prompt_raises(self):
        # 1 prompt x 2 seeds with batch_size 2: every batch would contain the
        # same prompt twice, so no valid composition exists.
        samples = _samples(1, (0, 1))
        with self.assertRaises(ValueError):
            common.make_compositions(samples, 1, 2, seed=1, max_attempts=50)

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            common.make_compositions(self.samples, 0, 4, seed=1)
        with self.assertRaises(ValueError):
            common.make_compositions(self.samples, 3, 0, seed=1)
        with self.assertRaises(ValueError):
            common.make_compositions([], 3, 4, seed=1)


# ---------------------------------------------------------------------------
# Static mask (no last-step forcing; num_compute == warmup OK)
# ---------------------------------------------------------------------------

class TestStaticMask(unittest.TestCase):
    def test_properties(self):
        cases = [
            (28, 18, 8), (28, 15, 8), (28, 9, 8), (28, 27, 8), (28, 8, 8),
            (8, 5, 2), (8, 7, 2), (8, 2, 2), (4, 3, 1), (4, 2, 1), (16, 12, 4),
        ]
        for total, k, warmup in cases:
            with self.subTest(total=total, k=k, warmup=warmup):
                mask = common.static_mask(total, k, warmup)
                self.assertEqual(len(mask), total)
                self.assertEqual(sum(mask), k)
                forced = max(warmup, 1)
                for i in range(forced):
                    self.assertEqual(mask[i], 1)     # forced compute prefix
                self.assertTrue(all(m in (0, 1) for m in mask))

    def test_last_step_not_forced(self):
        # the final step may be cached by a static mask.
        mask = common.static_mask(8, 3, 2)  # forced=2, remaining=1 -> middle
        self.assertEqual(sum(mask), 3)
        self.assertEqual(mask[-1], 0)
        # and a mask may cache everything after the forced prefix
        mask = common.static_mask(8, 2, 2)
        self.assertEqual(mask, [1, 1, 0, 0, 0, 0, 0, 0])

    def test_num_compute_equals_warmup_allowed(self):
        # num_compute == warmup is allowed (warmup-only compute).
        mask = common.static_mask(28, 8, 8)
        self.assertEqual(sum(mask), 8)
        self.assertEqual(mask[:8], [1] * 8)
        self.assertEqual(mask[8:], [0] * 20)

    def test_all_compute(self):
        self.assertEqual(common.static_mask(28, 28, 8), [1] * 28)
        self.assertEqual(common.static_mask(4, 4, 1), [1] * 4)

    def test_warmup_zero_clamped(self):
        # step 0 always computes in DBCache, so warmup=0 still forces mask[0]=1
        mask = common.static_mask(8, 3, 0)
        self.assertEqual(sum(mask), 3)
        self.assertEqual(mask[0], 1)
        with self.assertRaises(ValueError):
            common.static_mask(8, 0, 0)  # 0 computes < forced prefix of 1

    def test_errors(self):
        with self.assertRaises(ValueError):
            common.static_mask(28, 0, 8)
        with self.assertRaises(ValueError):
            common.static_mask(28, 29, 8)
        with self.assertRaises(ValueError):
            common.static_mask(28, 7, 8)    # num_compute < forced (8)
        with self.assertRaises(ValueError):
            common.static_mask(28, 5, 8)
        with self.assertRaises(ValueError):
            common.static_mask(28, 18, -1)
        with self.assertRaises(ValueError):
            common.static_mask(28, 18, 28)   # warmup >= total_steps
        with self.assertRaises(ValueError):
            common.static_mask(0, 1, 0)

    def test_bins_round_trip(self):
        for total, k, warmup in [(28, 18, 8), (28, 9, 8), (8, 5, 2),
                                 (4, 3, 1), (28, 28, 8), (16, 12, 4),
                                 (8, 2, 2), (28, 8, 8)]:
            with self.subTest(total=total, k=k, warmup=warmup):
                mask = common.static_mask(total, k, warmup)
                compute_bins, cache_bins = common.mask_to_bins(mask)
                rebuilt = common.steps_mask_from_bins(compute_bins, cache_bins, total)
                self.assertEqual(rebuilt, mask)

    def test_mask_to_bins_requires_leading_compute(self):
        with self.assertRaises(ValueError):
            common.mask_to_bins([0, 1, 1])

    def test_against_cache_dit_steps_mask(self):
        try:
            import cache_dit
        except ImportError:
            self.skipTest("cache-dit not installed")
        for total, k, warmup in [(28, 18, 8), (28, 9, 8), (8, 5, 2), (4, 3, 1),
                                 (8, 3, 2)]:
            with self.subTest(total=total, k=k, warmup=warmup):
                mask = common.static_mask(total, k, warmup)
                compute_bins, cache_bins = common.mask_to_bins(mask)
                lib = list(cache_dit.steps_mask(
                    compute_bins=compute_bins, cache_bins=cache_bins,
                    total_steps=total))
                # explicit bins do NOT force the last step in cache-dit 1.5.1
                self.assertEqual(lib, mask)


# ---------------------------------------------------------------------------
# Replay masks
# ---------------------------------------------------------------------------

class TestReplayMask(unittest.TestCase):
    def test_round_trip(self):
        mask = common.mask_from_skipped(8, [3, 5, 7])
        self.assertEqual(mask, [1, 1, 1, 0, 1, 0, 1, 0])
        self.assertEqual(common.skipped_from_mask(mask), [3, 5, 7])

    def test_final_step_may_be_skipped(self):
        mask = common.mask_from_skipped(4, [3])
        self.assertEqual(mask, [1, 1, 1, 0])
        self.assertEqual(common.skipped_from_mask(mask), [3])

    def test_empty_skipped(self):
        mask = common.mask_from_skipped(4, [])
        self.assertEqual(mask, [1, 1, 1, 1])

    def test_errors(self):
        with self.assertRaises(ValueError):
            common.mask_from_skipped(4, [0])       # step 0 can never be skipped
        with self.assertRaises(ValueError):
            common.mask_from_skipped(4, [4])       # out of range
        with self.assertRaises(ValueError):
            common.mask_from_skipped(4, [-1])     # out of range
        with self.assertRaises(ValueError):
            common.mask_from_skipped(4, [2, 2])   # duplicates


# ---------------------------------------------------------------------------
# run_config.json
# ---------------------------------------------------------------------------

class TestRunConfig(unittest.TestCase):
    def _cfg(self, **overrides):
        cfg = common.build_run_config(
            variant="dev", smoke=False, threshold=0.12, warmup=8,
            batch_size=4, compositions=3, composition_seed=20240601,
            seeds=[0, 1], steps=28, guidance=3.5, height=1024, width=1024,
            device="cuda",
            model_revision={"repo": "black-forest-labs/FLUX.1-dev",
                            "revision": "abc123"},
            lora=None,
            versions={"torch": "2.7.1", "diffusers": "0.36.0"},
            gpu_name="H100", prompts_sha256="deadbeef",
            arms=["A", "B", "C"], reset_every_call=True)
        cfg.update(overrides)
        return cfg

    def test_identical_configs_match(self):
        self.assertEqual(common.compare_run_config(self._cfg(), self._cfg()), [])

    def test_any_config_mismatch_detected(self):
        stored = self._cfg()
        for key, value in (("threshold", 0.2), ("warmup", 2), ("steps", 8),
                           ("guidance", 4.5), ("height", 512), ("seeds", [0]),
                           ("compositions", 2), ("gpu_name", "A100"),
                           ("prompts_sha256", "cafebabe"),
                           ("reset_every_call", False)):
            with self.subTest(key=key):
                current = self._cfg(**{key: value})
                mismatches = common.compare_run_config(stored, current)
                self.assertTrue(any(m.startswith(key + ":") for m in mismatches),
                                f"no mismatch reported for {key}: {mismatches}")

    def test_nested_mismatch_detected(self):
        stored = self._cfg()
        current = self._cfg()
        current["versions"] = dict(current["versions"], torch="2.8.0")
        mismatches = common.compare_run_config(stored, current)
        self.assertTrue(any(m.startswith("versions:") for m in mismatches))

    def test_arms_exempt(self):
        # "arms" only selects which arms to run; it never alters results, so
        # per-arm invocations (modal commits per arm) must not abort.
        stored = self._cfg(arms=["A"])
        current = self._cfg(arms=["A", "B", "C", "D", "E", "F", "R"])
        self.assertEqual(common.compare_run_config(stored, current), [])

    def test_missing_key_detected(self):
        stored = self._cfg()
        current = self._cfg()
        del current["gpu_name"]
        mismatches = common.compare_run_config(stored, current)
        self.assertTrue(any(m.startswith("gpu_name:") for m in mismatches))

    def test_reset_every_call_recorded(self):
        # reset_every_call affects results, so it is part of
        # the recorded and compared configuration.
        self.assertIs(self._cfg()["reset_every_call"], True)
        self.assertIs(self._cfg(reset_every_call=False)["reset_every_call"],
                      False)


# ---------------------------------------------------------------------------
# Atomic-batch resume planning
# ---------------------------------------------------------------------------

class TestPlanBatches(unittest.TestCase):
    def _expected(self):
        return [
            {"arm": "A", "composition": None, "batch_index": 0,
             "sample_ids": ["s1", "s2"]},
            {"arm": "A", "composition": None, "batch_index": 1,
             "sample_ids": ["s3"]},
        ]

    def _lines(self):
        return [
            {"arm": "A", "composition": None, "batch_index": 0,
             "sample_id": "s1", "image": "png/a.png"},
            {"arm": "A", "composition": None, "batch_index": 0,
             "sample_id": "s2", "image": "png/b.png"},
            {"arm": "A", "composition": None, "batch_index": 1,
             "sample_id": "s3", "image": "png/c.png"},
        ]

    def test_all_complete(self):
        plan = common.plan_batches(self._expected(), self._lines(),
                                   lambda rel: True)
        self.assertEqual(len(plan["complete"]), 2)
        self.assertEqual(plan["pending"], [])
        self.assertEqual(plan["stale"], [])

    def test_missing_png_makes_batch_pending_and_stale(self):
        plan = common.plan_batches(self._expected(), self._lines(),
                                   lambda rel: rel != "png/c.png")
        self.assertEqual([b["batch_index"] for b in plan["complete"]], [0])
        self.assertEqual([b["batch_index"] for b in plan["pending"]], [1])
        self.assertEqual([l["sample_id"] for l in plan["stale"]], ["s3"])

    def test_missing_row_makes_whole_batch_pending(self):
        lines = self._lines()[:1]  # only s1 of batch 0
        plan = common.plan_batches(self._expected(), lines, lambda rel: True)
        self.assertEqual(plan["complete"], [])
        self.assertEqual(len(plan["pending"]), 2)
        # the partial row is stale and will be dropped before the re-run
        self.assertEqual([l["sample_id"] for l in plan["stale"]], ["s1"])

    def test_duplicate_rows_make_batch_pending(self):
        lines = self._lines() + [dict(self._lines()[0])]  # duplicate s1 row
        plan = common.plan_batches(self._expected(), lines, lambda rel: True)
        self.assertEqual([b["batch_index"] for b in plan["pending"]], [0])
        self.assertEqual([b["batch_index"] for b in plan["complete"]], [1])
        stale_sids = sorted(l["sample_id"] for l in plan["stale"])
        self.assertEqual(stale_sids, ["s1", "s1", "s2"])

    def test_unknown_batch_key_is_stale(self):
        lines = self._lines() + [
            {"arm": "Z", "composition": None, "batch_index": 9,
             "sample_id": "s9", "image": "png/z.png"}]
        plan = common.plan_batches(self._expected(), lines, lambda rel: True)
        self.assertEqual(len(plan["complete"]), 2)
        self.assertEqual([l["sample_id"] for l in plan["stale"]], ["s9"])

    def test_extra_pending_keys_force_pending(self):
        # derived-arm batches whose recorded source no longer
        # matches are forced pending (and their rows dropped) via
        # extra_pending_keys, so a resume regenerates them.
        plan = common.plan_batches(self._expected(), self._lines(),
                                   lambda rel: True,
                                   extra_pending_keys={("A", None, 0)})
        self.assertEqual([b["batch_index"] for b in plan["pending"]], [0])
        self.assertEqual([b["batch_index"] for b in plan["complete"]], [1])
        self.assertEqual(sorted(l["sample_id"] for l in plan["stale"]),
                         ["s1", "s2"])


# ---------------------------------------------------------------------------
# Derived-arm staleness: each F row records its source D
# skipped_steps, R its C schedule, E the mask; a row whose source differs
# from the CURRENT source rows is stale and regenerated on resume.
# ---------------------------------------------------------------------------

class TestDerivedStaleness(unittest.TestCase):
    STEPS = 8
    WARMUP = 2
    SIDS = ["s1", "s2"]

    def _expected(self):
        return [
            {"arm": "C", "composition": None, "batch_index": 0,
             "sample_ids": ["s1"]},
            {"arm": "C", "composition": None, "batch_index": 1,
             "sample_ids": ["s2"]},
            {"arm": "D", "composition": 0, "batch_index": 0,
             "sample_ids": ["s1", "s2"]},
            {"arm": "E", "composition": 0, "batch_index": 0,
             "sample_ids": ["s1", "s2"]},
            {"arm": "F", "composition": 0, "batch_index": 0,
             "sample_ids": ["s1"]},
            {"arm": "F", "composition": 0, "batch_index": 1,
             "sample_ids": ["s2"]},
            {"arm": "R", "composition": None, "batch_index": 0,
             "sample_ids": ["s1"]},
            {"arm": "R", "composition": None, "batch_index": 1,
             "sample_ids": ["s2"]},
        ]

    def _lines(self):
        c = [
            {"arm": "C", "composition": None, "sample_id": "s1",
             "skipped_steps": [2, 6], "steps_computed": 6},
            {"arm": "C", "composition": None, "sample_id": "s2",
             "skipped_steps": [3], "steps_computed": 6},
        ]
        d = [
            {"arm": "D", "composition": 0, "sample_id": "s1",
             "skipped_steps": [3, 5]},
            {"arm": "D", "composition": 0, "sample_id": "s2",
             "skipped_steps": [4]},
        ]
        e_mask = common.e_mask_from_c_rows(c, self.SIDS, self.STEPS, self.WARMUP)
        e = [{"arm": "E", "composition": 0, "sample_id": sid,
              "steps_mask": list(e_mask)} for sid in self.SIDS]
        f = [
            {"arm": "F", "composition": 0, "sample_id": "s1",
             "source_skipped_steps": [3, 5],
             "steps_mask": common.mask_from_skipped(self.STEPS, [3, 5])},
            {"arm": "F", "composition": 0, "sample_id": "s2",
             "source_skipped_steps": [4],
             "steps_mask": common.mask_from_skipped(self.STEPS, [4])},
        ]
        r = [
            {"arm": "R", "composition": None, "sample_id": "s1",
             "source_skipped_steps": [2, 6],
             "steps_mask": common.mask_from_skipped(self.STEPS, [2, 6])},
            {"arm": "R", "composition": None, "sample_id": "s2",
             "source_skipped_steps": [3],
             "steps_mask": common.mask_from_skipped(self.STEPS, [3])},
        ]
        return c + d + e + f + r

    def _stale(self, lines, pending_keys=()):
        return common.derived_stale_batch_keys(
            lines, self._expected(), self.SIDS, self.STEPS, self.WARMUP,
            set(pending_keys))

    def test_consistent_rows_not_stale(self):
        self.assertEqual(self._stale(self._lines()), set())

    def test_f_source_skipped_steps_mismatch_is_stale(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F" and l["sample_id"] == "s1":
                l["source_skipped_steps"] = [3]  # the D row now says [3, 5]
        self.assertEqual(self._stale(lines), {("F", 0, 0)})

    def test_f_mask_mismatch_is_stale(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F" and l["sample_id"] == "s1":
                l["steps_mask"] = common.mask_from_skipped(self.STEPS, [3])
        self.assertEqual(self._stale(lines), {("F", 0, 0)})

    def test_f_missing_source_row_is_stale(self):
        lines = [l for l in self._lines()
                 if not (l["arm"] == "D" and l["sample_id"] == "s1")]
        self.assertEqual(self._stale(lines), {("F", 0, 0)})

    def test_pending_source_batch_makes_derived_rows_stale(self):
        # the D batch will be regenerated, so every F row replaying it is
        # stale too
        self.assertEqual(self._stale(self._lines(), {("D", 0, 0)}),
                         {("F", 0, 0), ("F", 0, 1)})

    def test_r_source_mismatch_is_stale(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "R" and l["sample_id"] == "s1":
                l["source_skipped_steps"] = [2]  # the C row now says [2, 6]
        self.assertEqual(self._stale(lines), {("R", None, 0)})

    def test_pending_c_batch_makes_e_and_r_stale(self):
        self.assertEqual(self._stale(self._lines(), {("C", None, 0)}),
                         {("E", 0, 0), ("R", None, 0)})

    def test_e_mask_mismatch_is_stale(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "E" and l["sample_id"] == "s1":
                l["steps_mask"] = [1] * self.STEPS
        self.assertEqual(self._stale(lines), {("E", 0, 0)})

    def test_incomplete_c_rows_make_e_stale(self):
        # the E mask needs exactly all C samples; with one
        # missing it cannot be recomputed, so every E batch is regenerated
        # (and the R row whose C source disappeared is stale too).
        lines = [l for l in self._lines()
                 if not (l["arm"] == "C" and l["sample_id"] == "s2")]
        self.assertEqual(self._stale(lines), {("E", 0, 0), ("R", None, 1)})


# ---------------------------------------------------------------------------
# Arm E mask source coverage: exactly all C samples, else error
# ---------------------------------------------------------------------------

class TestEMaskFromCRows(unittest.TestCase):
    STEPS = 8
    WARMUP = 2
    SIDS = ["s1", "s2"]

    def _c_lines(self, steps_computed=(6, 6), sids=("s1", "s2")):
        return [{"arm": "C", "composition": None, "sample_id": sid,
                 "steps_computed": sc}
                for sid, sc in zip(sids, steps_computed)]

    def test_exact_coverage_builds_mask(self):
        mask = common.e_mask_from_c_rows(
            self._c_lines(), self.SIDS, self.STEPS, self.WARMUP)
        # mean steps_computed = 6 -> a static mask with 6 computed steps
        self.assertEqual(mask, common.static_mask(self.STEPS, 6, self.WARMUP))
        self.assertEqual(sum(mask), 6)

    def test_mean_is_rounded(self):
        # mean(5, 6) = 5.5 -> rounds to 6 computed steps
        mask = common.e_mask_from_c_rows(
            self._c_lines((5, 6)), self.SIDS, self.STEPS, self.WARMUP)
        self.assertEqual(sum(mask), 6)

    def test_missing_sample_raises(self):
        with self.assertRaises(ValueError):
            common.e_mask_from_c_rows(
                self._c_lines(sids=("s1",)), self.SIDS,
                self.STEPS, self.WARMUP)

    def test_extra_sample_raises(self):
        with self.assertRaises(ValueError):
            common.e_mask_from_c_rows(
                self._c_lines((6, 6, 6), ("s1", "s2", "s3")), self.SIDS,
                self.STEPS, self.WARMUP)

    def test_duplicate_sample_raises(self):
        lines = self._c_lines() + [dict(self._c_lines()[0])]
        with self.assertRaises(ValueError):
            common.e_mask_from_c_rows(lines, self.SIDS, self.STEPS, self.WARMUP)

    def test_missing_steps_computed_raises(self):
        lines = self._c_lines()
        del lines[0]["steps_computed"]
        with self.assertRaises(ValueError):
            common.e_mask_from_c_rows(lines, self.SIDS, self.STEPS, self.WARMUP)


# ---------------------------------------------------------------------------
# Manifest IO: rewrites are atomic (temp file + os.replace);
# loading tolerates (drops) only a truncated FINAL line.
# ---------------------------------------------------------------------------

class TestManifestIO(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = os.path.join(self._tmp.name, "manifest.jsonl")

    def _write_raw(self, text):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_missing_file(self):
        self.assertEqual(common.load_manifest(self.path), ([], False))

    def test_write_then_load_round_trip(self):
        lines = [{"arm": "A", "sample_id": "s1"},
                 {"arm": "B", "sample_id": "s2"}]
        common.write_manifest(self.path, lines)
        self.assertEqual(common.load_manifest(self.path), (lines, False))
        # the atomic temp-file + os.replace rewrite leaves no temp file behind
        self.assertFalse(os.path.exists(self.path + ".tmp"))

    def test_write_replaces_existing_file(self):
        common.write_manifest(self.path, [{"arm": "A"}])
        common.write_manifest(self.path, [{"arm": "B"}, {"arm": "C"}])
        self.assertEqual(common.load_manifest(self.path),
                         ([{"arm": "B"}, {"arm": "C"}], False))

    def test_truncated_final_line_is_dropped(self):
        # a crash mid-write leaves a truncated final line; it is dropped and
        # reported so the runner can rewrite the manifest before appending
        self._write_raw('{"arm": "A", "sample_id": "s1"}\n{"arm": "B", "sam')
        lines, dropped = common.load_manifest(self.path)
        self.assertEqual(lines, [{"arm": "A", "sample_id": "s1"}])
        self.assertTrue(dropped)

    def test_malformed_middle_line_raises(self):
        # only the FINAL line may be dropped; corruption anywhere else is
        # an error, not silently tolerated
        self._write_raw('{"arm": "A"}\nnot json\n{"arm": "B"}\n')
        with self.assertRaises(ValueError):
            common.load_manifest(self.path)

    def test_newline_terminated_malformed_final_line_raises(self):
        # the same truncation as the tolerated crash mid-write, but WITH a
        # trailing newline: the record was fully written and is still
        # malformed, so it is corruption and must raise, not be dropped
        self._write_raw('{"arm": "A"}\n{"arm": "B", "sam\n')
        with self.assertRaises(ValueError):
            common.load_manifest(self.path)

    def test_garbage_final_line_without_newline_raises(self):
        # no trailing newline, but the record is not an incomplete JSON
        # document: only an INCOMPLETE final record may be dropped
        self._write_raw('{"arm": "A"}\nnot json')
        with self.assertRaises(ValueError):
            common.load_manifest(self.path)

    def test_complete_but_malformed_final_line_without_newline_raises(self):
        # a fully written but invalid record (parse error mid-line) raises
        # even without a trailing newline
        self._write_raw('{"arm": "A"}\n{"a": }')
        with self.assertRaises(ValueError):
            common.load_manifest(self.path)

    def test_valid_final_line_without_newline_is_kept(self):
        # a crash after the record was written but before the newline
        # loses nothing: the complete record is kept, nothing dropped
        self._write_raw('{"arm": "A"}\n{"arm": "B"}')
        lines, dropped = common.load_manifest(self.path)
        self.assertEqual(lines, [{"arm": "A"}, {"arm": "B"}])
        self.assertFalse(dropped)


# ---------------------------------------------------------------------------
# Resume precondition: a non-empty manifest.jsonl without run_config.json
# aborts -- the results' configuration would be unknown.
# ---------------------------------------------------------------------------

class TestResumeConfigPrecondition(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.manifest = os.path.join(self._tmp.name, "manifest.jsonl")
        self.rc = os.path.join(self._tmp.name, "run_config.json")

    def _write(self, path, text):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_fresh_dir_ok(self):
        self.assertIsNone(common.resume_config_error(self.manifest, self.rc))

    def test_empty_manifest_without_run_config_ok(self):
        self._write(self.manifest, "")
        self.assertIsNone(common.resume_config_error(self.manifest, self.rc))
        self._write(self.manifest, "\n  \n")
        self.assertIsNone(common.resume_config_error(self.manifest, self.rc))

    def test_nonempty_manifest_without_run_config_aborts(self):
        self._write(self.manifest, '{"arm": "A"}\n')
        err = common.resume_config_error(self.manifest, self.rc)
        self.assertIsNotNone(err)
        self.assertIn("run_config.json", err)

    def test_truncated_tail_without_run_config_aborts(self):
        # even a single incomplete record means results exist whose
        # configuration is unknown
        self._write(self.manifest, '{"arm": "A"')
        self.assertIsNotNone(common.resume_config_error(self.manifest, self.rc))

    def test_nonempty_manifest_with_run_config_ok(self):
        self._write(self.manifest, '{"arm": "A"}\n')
        self._write(self.rc, "{}")
        self.assertIsNone(common.resume_config_error(self.manifest, self.rc))


# ---------------------------------------------------------------------------
# Shadow wrapper (fake manager mirroring CachedContextManager.similarity)
# ---------------------------------------------------------------------------

if HAVE_TORCH:

    class FakeManager:
        """Mirror of CachedContextManager.similarity's decision math
        (.ref/cache_dit/caching/cache_contexts/cache_manager.py)."""

        def __init__(self):
            self.last_diff = None
            self.step = 3
            self.separate_cfg = False
            self.separate_cfg_step = False
            self.cfg_diff_separate = True

        def similarity(self, t1, t2, *, threshold, parallelized=False, prefix="Fn"):
            if threshold <= 0.0:
                self.last_diff = -0.0
                return False
            if threshold >= 1.0:
                self.last_diff = -1.0
                return True
            if tuple(t1.shape) != tuple(t2.shape):
                self.last_diff = -2.0
                return False
            if (self.enable_separate_cfg() and self.is_separate_cfg_step()
                    and not self.cfg_diff_compute_separate()
                    and self.get_current_step_residual_diff() is not None):
                diff = self.get_current_step_residual_diff()
            else:
                diff = ((t1 - t2).abs().mean() / t1.abs().mean()).item()
            self.last_diff = diff
            return diff < threshold

        def get_current_step(self):
            return self.step

        def get_current_step_residual_diff(self):
            return self.last_diff

        def enable_separate_cfg(self):
            return self.separate_cfg

        def is_separate_cfg_step(self):
            return self.separate_cfg_step

        def cfg_diff_compute_separate(self):
            return self.cfg_diff_separate


    def _expected_row_diffs(t1, t2):
        """Independent per-row diff computation in plain Python."""
        a, b = t1.tolist(), t2.tolist()
        out = []
        for ra, rb in zip(a, b):
            fa = [abs(x) for row in ra for x in row]
            fd = [abs(x - y) for row_a, row_b in zip(ra, rb)
                  for x, y in zip(row_a, row_b)]
            out.append((sum(fd) / len(fd)) / (sum(fa) / len(fa)))
        return out


    @unittest.skipUnless(HAVE_TORCH, "torch required")
    class TestShadow(unittest.TestCase):
        def setUp(self):
            self.t1 = torch.tensor([[[1.0, 2.0], [3.0, 4.0]],
                                    [[2.0, 4.0], [6.0, 8.0]]])
            self.t2 = torch.tensor([[[1.5, 2.0], [3.0, 5.0]],
                                    [[2.0, 4.0], [6.0, 8.0]]])

        def test_returns_identical_value(self):
            manager = FakeManager()
            original = manager.similarity
            wrapped_manager = FakeManager()
            sh = shadow.SimilarityShadow(wrapped_manager, 0.1).install()
            cases = [
                (self.t1, self.t2, 0.1),    # eligible, batch decision True
                (self.t1, self.t2, 0.05),   # eligible, batch decision False
                (self.t1, self.t2, 0.0),    # threshold disabled
                (self.t1, self.t2, 1.5),    # always similar
                (self.t1, self.t2[:, :1], 0.1),  # shape mismatch
            ]
            for t1, t2, thr in cases:
                with self.subTest(thr=thr, shape=tuple(t2.shape)):
                    expected = original(t1, t2, threshold=thr)
                    got = wrapped_manager.similarity(t1, t2, threshold=thr)
                    self.assertEqual(got, expected)
            # only the two eligible calls were recorded
            self.assertEqual(len(sh.records), 2)

        def test_per_row_math(self):
            manager = FakeManager()
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            result = manager.similarity(self.t1, self.t2, threshold=0.1)
            self.assertEqual(len(sh.records), 1)
            rec = sh.records[0]

            expected_rows = _expected_row_diffs(self.t1, self.t2)
            self.assertEqual(len(rec["rows"]), 2)
            for row, expected in zip(rec["rows"], expected_rows):
                self.assertAlmostEqual(row["diff"], expected, places=6)
                self.assertEqual(row["below"], expected < 0.1)

            # batch decision and batch diff next to the per-row values
            flat_a = [abs(x) for row in self.t1.tolist() for r in row for x in r]
            flat_d = [abs(x - y) for ra, rb in zip(self.t1.tolist(), self.t2.tolist())
                      for r1, r2 in zip(ra, rb) for x, y in zip(r1, r2)]
            expected_batch = (sum(flat_d) / len(flat_d)) / (sum(flat_a) / len(flat_a))
            self.assertAlmostEqual(rec["batch_diff"], expected_batch, places=6)
            self.assertEqual(rec["batch_decision"], result)
            self.assertEqual(rec["batch_decision"], expected_batch < 0.1)
            self.assertEqual(rec["step"], 3)
            self.assertEqual(rec["threshold"], 0.1)

            # this fixture deliberately produces a row/batch disagreement:
            # row 0 diff 0.15 >= 0.1 while the batch diff 0.05 < 0.1
            self.assertAlmostEqual(expected_rows[0], 0.15, places=6)
            self.assertAlmostEqual(expected_batch, 0.05, places=6)
            self.assertNotEqual(rec["rows"][0]["below"], rec["batch_decision"])
            self.assertEqual(rec["rows"][1]["below"], rec["batch_decision"])

        def test_zero_denominator_guard(self):
            # a row with mean(|t1_i|) == 0 yields a non-finite
            # diff; the record stores diff=None and below=False (the library's
            # `diff < threshold` is False for non-finite diffs) and stays
            # JSON-safe.
            t1 = torch.tensor([[[0.0, 0.0], [0.0, 0.0]],
                               [[1.0, 2.0], [3.0, 4.0]]])
            t2 = torch.tensor([[[1.0, 1.0], [1.0, 1.0]],
                               [[1.0, 2.0], [3.0, 4.0]]])
            manager = FakeManager()
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            result = manager.similarity(t1, t2, threshold=0.1)
            self.assertEqual(len(sh.records), 1)
            rec = sh.records[0]
            self.assertIsNone(rec["rows"][0]["diff"])
            self.assertFalse(rec["rows"][0]["below"])
            # row 1 is identical -> diff 0.0 -> below True
            self.assertIsNotNone(rec["rows"][1]["diff"])
            self.assertTrue(rec["rows"][1]["below"])
            # batch diff is non-finite (mean|t1| > 0 here, so finite) -- just
            # check the record is JSON-serializable and decision consistent
            import json
            json.dumps(rec)
            self.assertEqual(rec["batch_decision"], result)

        def test_no_record_on_ineligible(self):
            manager = FakeManager()
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            self.assertFalse(manager.similarity(self.t1, self.t2, threshold=0.0))
            self.assertTrue(manager.similarity(self.t1, self.t2, threshold=1.5))
            self.assertFalse(manager.similarity(self.t1, self.t2[:, :1], threshold=0.1))
            self.assertEqual(sh.records, [])

        def test_separate_cfg_reuse_not_recorded(self):
            manager = FakeManager()
            manager.separate_cfg = True
            manager.separate_cfg_step = True
            manager.cfg_diff_separate = False
            manager.last_diff = 0.05  # diff reused from the non-CFG step
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            result = manager.similarity(self.t1, self.t2, threshold=0.1)
            self.assertTrue(result)  # 0.05 < 0.1 via the reused diff
            self.assertEqual(sh.records, [])

        def test_inputs_not_modified(self):
            manager = FakeManager()
            shadow.SimilarityShadow(manager, 0.1).install()
            t1c, t2c = self.t1.clone(), self.t2.clone()
            manager.similarity(self.t1, self.t2, threshold=0.1)
            self.assertTrue(torch.equal(self.t1, t1c))
            self.assertTrue(torch.equal(self.t2, t2c))

        def test_uninstall_restores(self):
            manager = FakeManager()
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            manager.similarity(self.t1, self.t2, threshold=0.1)
            self.assertEqual(len(sh.records), 1)
            sh.uninstall()
            manager.similarity(self.t1, self.t2, threshold=0.1)
            self.assertEqual(len(sh.records), 1)  # no new records
            self.assertNotIn("similarity", vars(manager))  # class method restored

        def test_double_install_raises(self):
            manager = FakeManager()
            sh = shadow.SimilarityShadow(manager, 0.1).install()
            with self.assertRaises(RuntimeError):
                sh.install()

        def test_rows_for_sample(self):
            records = [
                {"step": 9, "prefix": "Fn", "batch_decision": True,
                 "batch_diff": 0.05,
                 "rows": [{"row": 0, "diff": 0.01, "below": True},
                          {"row": 1, "diff": 0.20, "below": False}]},
                {"step": 10, "prefix": "Fn", "batch_decision": False,
                 "batch_diff": 0.30,
                 "rows": [{"row": 0, "diff": 0.40, "below": False},
                          {"row": 1, "diff": 0.10, "below": True}]},
            ]
            row1 = shadow.rows_for_sample(records, 1)
            self.assertEqual(len(row1), 2)
            self.assertEqual(row1[0]["diff_i"], 0.20)
            self.assertFalse(row1[0]["below_i"])
            self.assertTrue(row1[0]["batch_decision"])
            self.assertEqual(row1[1]["step"], 10)
            self.assertTrue(row1[1]["below_i"])
            self.assertFalse(row1[1]["batch_decision"])
            self.assertEqual(shadow.rows_for_sample(records, 5), [])


# ---------------------------------------------------------------------------
# Analysis math
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestAnalysis(unittest.TestCase):
    N_COMP = 2

    def _lines(self, variant="dev", sid="p01-s0"):
        lines = []

        def rec(arm, comp, **kw):
            d = {"arm": arm, "variant": variant, "sample_id": sid,
                 "composition": comp, "batch_index": 0, "batch_size": 1,
                 "steps_computed": 10, "wall_time_sec": 1.0}
            d.update(kw)
            lines.append(d)
            return d

        rec("A", None)
        rec("B", 0)
        rec("C", None)
        for c in range(self.N_COMP):
            rec("D", c, steps_computed=12)
        rec("E", 0)
        for c in range(self.N_COMP):
            rec("F", c)
        rec("R", None)
        return lines

    def _vs_a(self, lines, lpips_map):
        """lpips_map: (arm, composition) -> lpips vs A."""
        vs_a = {}
        for l in lines:
            key = (l["variant"], l["sample_id"], l["arm"], l["composition"])
            vs_a[key] = {"lpips": lpips_map.get((l["arm"], l["composition"]), 0.0),
                         "psnr": 30.0}
        return vs_a

    def _full_metrics(self, lines):
        return self._vs_a(lines, {
            ("A", None): 0.0,
            ("B", 0): 0.02,
            ("C", None): 0.05,
            ("D", 0): 0.08, ("D", 1): 0.12,
            ("E", 0): 0.06,
            ("F", 0): 0.08, ("F", 1): 0.12,
            ("R", None): 0.05,
        })

    # --- full matrix validation ---

    def test_full_matrix_ok(self):
        self.assertEqual(analyze.validate_full_matrix(
            self._lines(), self.N_COMP, ["p01-s0"]), [])

    def test_full_matrix_missing_arm(self):
        lines = [l for l in self._lines() if l["arm"] != "R"]
        errors = analyze.validate_full_matrix(lines, self.N_COMP, ["p01-s0"])
        self.assertTrue(any("arm R" in e for e in errors))

    def test_full_matrix_missing_composition(self):
        lines = [l for l in self._lines()
                 if not (l["arm"] == "D" and l["composition"] == 1)]
        errors = analyze.validate_full_matrix(lines, self.N_COMP, ["p01-s0"])
        self.assertTrue(any("arm D" in e for e in errors))

    def test_full_matrix_wrong_single_composition(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "B":
                l["composition"] = None
        errors = analyze.validate_full_matrix(lines, self.N_COMP, ["p01-s0"])
        self.assertTrue(any("arm B" in e for e in errors))

    def test_full_matrix_empty(self):
        self.assertTrue(analyze.validate_full_matrix(
            [], self.N_COMP, ["p01-s0"]))

    def test_full_matrix_missing_expected_sample(self):
        # the expected ids come from prompts.json x the
        # run_config seeds, so a manifest missing one of them is invalid
        # even when it is internally consistent.
        errors = analyze.validate_full_matrix(
            self._lines(), self.N_COMP, ["p01-s0", "p01-s1"])
        self.assertTrue(any("missing expected samples" in e for e in errors))

    def test_full_matrix_unexpected_sample(self):
        # exact equality -- a sample outside the prompts x
        # seeds matrix is rejected, not silently analyzed.
        lines = self._lines() + self._lines(sid="p99-s9")
        errors = analyze.validate_full_matrix(lines, self.N_COMP, ["p01-s0"])
        self.assertTrue(any("unexpected samples" in e for e in errors))

    # --- primary harm ---

    def test_harm_formula(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(lines)
        out = analyze.compute_harm(vs_a, index)
        entry = out["dev"]["p01-s0"]
        # harm = mean([F0 - C, F1 - C]) = mean([0.08-0.05, 0.12-0.05]) = 0.05
        self.assertAlmostEqual(entry["harm"], 0.05)
        self.assertAlmostEqual(entry["per_composition"][0], 0.03)
        self.assertAlmostEqual(entry["per_composition"][1], 0.07)
        self.assertAlmostEqual(entry["c"], 0.05)
        self.assertAlmostEqual(entry["f"], 0.10)

    def test_harm_missing_pairs_error(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(lines)
        del vs_a[("dev", "p01-s0", "F", 1)]
        with self.assertRaises(ValueError) as ctx:
            analyze.compute_harm(vs_a, index)
        self.assertIn("p01-s0", str(ctx.exception))

        lines = [l for l in self._lines() if l["arm"] != "F"]
        with self.assertRaises(ValueError):
            analyze.compute_harm(self._full_metrics(self._lines()),
                                 analyze.index_records(lines))

    # --- secondary excess ---

    def test_excess_formula(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(lines)
        out = analyze.compute_excess(vs_a, index)
        entry = out["dev"]["p01-s0"]
        # D averaged over compositions: (0.08 + 0.12) / 2 = 0.10
        self.assertAlmostEqual(entry["d"], 0.10)
        self.assertAlmostEqual(entry["c"], 0.05)
        self.assertAlmostEqual(entry["b"], 0.02)
        # excess = (D - C) - B = (0.10 - 0.05) - 0.02 = 0.03
        self.assertAlmostEqual(entry["excess"], 0.03)
        self.assertEqual(entry["n_compositions"], self.N_COMP)

    def test_excess_missing_pairs_error(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(lines)
        del vs_a[("dev", "p01-s0", "B", 0)]
        with self.assertRaises(ValueError) as ctx:
            analyze.compute_excess(vs_a, index)
        self.assertIn("p01-s0", str(ctx.exception))

    # --- replay check ---

    def test_replay_check(self):
        ok = analyze.replay_check({("dev", "p01-s0"): {"lpips": 0.003, "psnr": 40.0},
                                   ("dev", "p01-s1"): {"lpips": 0.001, "psnr": 40.0}})
        self.assertTrue(ok["passed"])
        self.assertAlmostEqual(ok["max_lpips_r_vs_c"], 0.003)
        self.assertEqual(ok["threshold"], 0.005)

        bad = analyze.replay_check({("dev", "p01-s0"): {"lpips": 0.01, "psnr": 40.0}})
        self.assertFalse(bad["passed"])

        self.assertIsNone(analyze.replay_check({}))

    # --- E vs C (signed) ---

    def test_e_vs_c_signed(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(lines)
        out = analyze.e_vs_c(vs_a, index, lines)
        self.assertEqual(out["n"], 1)
        # signed: E - C = 0.06 - 0.05 = +0.01 (not abs)
        self.assertAlmostEqual(out["median_signed_diff"], 0.01)
        self.assertAlmostEqual(out["mean_steps_e"], 10.0)
        self.assertAlmostEqual(out["mean_steps_d"], 12.0)

    def test_e_vs_c_negative_signed(self):
        lines = self._lines()
        index = analyze.index_records(lines)
        vs_a = self._vs_a(lines, {("A", None): 0.0, ("B", 0): 0.02,
                                  ("C", None): 0.05, ("D", 0): 0.08,
                                  ("D", 1): 0.12, ("E", 0): 0.03,
                                  ("F", 0): 0.08, ("F", 1): 0.12,
                                  ("R", None): 0.05})
        out = analyze.e_vs_c(vs_a, index, lines)
        self.assertAlmostEqual(out["median_signed_diff"], -0.02)

    def test_e_vs_c_absent_or_missing(self):
        lines = [l for l in self._lines() if l["arm"] != "E"]
        index = analyze.index_records(lines)
        vs_a = self._full_metrics(self._lines())
        self.assertIsNone(analyze.e_vs_c(vs_a, index, lines))

        lines = self._lines()
        bad_lines = [l for l in lines if l["arm"] != "C"]
        with self.assertRaises(ValueError):
            analyze.e_vs_c(vs_a, analyze.index_records(bad_lines), bad_lines)

    # --- gates ---

    def test_gates(self):
        dis_ok = {"total": 100, "disagreements": 3, "rate": 0.03}
        dis_bad = {"total": 100, "disagreements": 10, "rate": 0.10}
        dis_none = {"total": 0, "disagreements": 0, "rate": None}
        e_c_ok = {"median_signed_diff": 0.005, "mean_steps_e": 10.0,
                  "mean_steps_d": 12.0, "n": 32}
        e_c_diff_bad = {"median_signed_diff": 0.05, "mean_steps_e": 10.0,
                        "mean_steps_d": 12.0, "n": 32}
        e_c_steps_bad = {"median_signed_diff": 0.005, "mean_steps_e": 13.0,
                         "mean_steps_d": 12.0, "n": 32}
        e_c_negative = {"median_signed_diff": -0.05, "mean_steps_e": 10.0,
                        "mean_steps_d": 12.0, "n": 32}

        gates = analyze.evaluate_gates(0.005, dis_ok, e_c_ok)
        self.assertTrue(gates[0]["passed"])
        self.assertTrue(gates[1]["passed"])

        gates = analyze.evaluate_gates(0.005, dis_bad, e_c_ok)
        self.assertFalse(gates[0]["passed"])   # disagreement >= 5%
        self.assertTrue(gates[1]["passed"])

        gates = analyze.evaluate_gates(0.02, dis_ok, e_c_ok)
        self.assertFalse(gates[0]["passed"])   # harm >= 0.01

        gates = analyze.evaluate_gates(0.005, dis_none, e_c_ok)
        self.assertFalse(gates[0]["passed"])   # no shadow data

        gates = analyze.evaluate_gates(0.005, dis_ok, e_c_diff_bad)
        self.assertFalse(gates[1]["passed"])   # signed diff > 0.01

        gates = analyze.evaluate_gates(0.005, dis_ok, e_c_steps_bad)
        self.assertFalse(gates[1]["passed"])   # E computes more steps than D

        # signed, not abs: a negative diff passes the LPIPS comparison
        gates = analyze.evaluate_gates(0.005, dis_ok, e_c_negative)
        self.assertTrue(gates[1]["passed"])

        gates = analyze.evaluate_gates(0.005, dis_ok, None)
        self.assertFalse(gates[1]["passed"])   # not evaluable

    # --- misc stats ---

    def test_bootstrap_ci_clustered(self):
        values = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        clusters = ["p01", "p01", "p01", "p02", "p02", "p02"]
        a = analyze.bootstrap_ci_clustered(values, clusters, n_boot=500, seed=42)
        b = analyze.bootstrap_ci_clustered(values, clusters, n_boot=500, seed=42)
        self.assertEqual(a, b)  # deterministic
        self.assertAlmostEqual(a["point"], 0.5)
        self.assertGreaterEqual(a["lo"], 0.0)
        self.assertLessEqual(a["hi"], 1.0)
        self.assertLessEqual(a["lo"], a["point"])
        self.assertGreaterEqual(a["hi"], a["point"])
        with self.assertRaises(ValueError):
            analyze.bootstrap_ci_clustered(values, clusters[:3])
        with self.assertRaises(ValueError):
            analyze.bootstrap_ci_clustered([], [])

    def test_disagreement_rate(self):
        lines = [
            {"arm": "D", "shadow": [
                {"below_i": True, "batch_decision": True},
                {"below_i": False, "batch_decision": True},   # disagree
                {"below_i": False, "batch_decision": False},
                {"below_i": True, "batch_decision": False},   # disagree
            ]},
            {"arm": "D", "shadow": [
                {"below_i": True, "batch_decision": True},
            ]},
            {"arm": "C", "shadow": None},
            {"arm": "D", "shadow": [{"below_i": None, "batch_decision": True}]},
        ]
        dis = analyze.disagreement_rate(lines)
        self.assertEqual(dis["total"], 5)
        self.assertEqual(dis["disagreements"], 2)
        self.assertAlmostEqual(dis["rate"], 0.4)

        empty = analyze.disagreement_rate([{"arm": "D", "shadow": None}])
        self.assertEqual(empty["total"], 0)
        self.assertIsNone(empty["rate"])

    def test_wall_time_per_sample(self):
        lines = [
            {"arm": "D", "wall_time_sec": 8.0, "batch_size": 4},
            {"arm": "D", "wall_time_sec": 4.0, "batch_size": 2},
            {"arm": "C", "wall_time_sec": 99.0, "batch_size": 1},
        ]
        self.assertAlmostEqual(analyze.wall_time_per_sample(lines, "D"), 2.0)
        self.assertIsNone(analyze.wall_time_per_sample(lines, "E"))

    def test_median_and_percentile(self):
        self.assertEqual(analyze.median([3, 1, 2]), 2)
        self.assertEqual(analyze.median([4, 1, 3, 2]), 2.5)
        with self.assertRaises(ValueError):
            analyze.median([])
        self.assertEqual(analyze.percentile([0, 10], 90), 9.0)
        self.assertEqual(analyze.percentile([5], 90), 5)
        self.assertEqual(analyze.percentile([0, 1, 2, 3, 4], 0), 0)
        self.assertEqual(analyze.percentile([0, 1, 2, 3, 4], 100), 4)
        with self.assertRaises(ValueError):
            analyze.percentile([], 50)


# ---------------------------------------------------------------------------
# Derived-schedule verification in analyze.py: F/R/E schedules
# are verified against the CURRENT D/C rows and any mismatch is an error.
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestVerifyDerivedSchedules(unittest.TestCase):
    STEPS = 8
    WARMUP = 2
    SIDS = ["s1", "s2"]

    def _lines(self):
        lines = []

        def rec(arm, sid, comp=None, **kw):
            d = {"arm": arm, "variant": "dev", "sample_id": sid,
                 "composition": comp}
            d.update(kw)
            lines.append(d)
            return d

        rec("C", "s1", skipped_steps=[2, 6], steps_computed=6)
        rec("C", "s2", skipped_steps=[3], steps_computed=6)
        rec("D", "s1", 0, skipped_steps=[3, 5])
        rec("D", "s2", 0, skipped_steps=[4])
        e_mask = common.e_mask_from_c_rows(
            [l for l in lines if l["arm"] == "C"], self.SIDS,
            self.STEPS, self.WARMUP)
        e_skipped = common.skipped_from_mask(e_mask)
        for sid in self.SIDS:
            rec("E", sid, 0, steps_mask=list(e_mask),
                skipped_steps=list(e_skipped), num_steps=self.STEPS,
                steps_computed=self.STEPS - len(e_skipped))
        for sid, src in (("s1", [3, 5]), ("s2", [4])):
            rec("F", sid, 0, source_skipped_steps=src,
                steps_mask=common.mask_from_skipped(self.STEPS, src),
                skipped_steps=list(src), num_steps=self.STEPS,
                steps_computed=self.STEPS - len(src))
        for sid, src in (("s1", [2, 6]), ("s2", [3])):
            rec("R", sid, None, source_skipped_steps=src,
                steps_mask=common.mask_from_skipped(self.STEPS, src),
                skipped_steps=list(src), num_steps=self.STEPS,
                steps_computed=self.STEPS - len(src))
        return lines

    def _verify(self, lines):
        return analyze.verify_derived_schedules(
            lines, steps=self.STEPS, warmup=self.WARMUP,
            expected_sample_ids=self.SIDS)

    def test_consistent_schedules_pass(self):
        self.assertEqual(self._verify(self._lines()), [])

    def test_f_source_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F" and l["sample_id"] == "s1":
                l["source_skipped_steps"] = [3]  # the D row now says [3, 5]
        errors = self._verify(lines)
        self.assertTrue(any("arm F" in e and "s1" in e for e in errors))

    def test_f_mask_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F" and l["sample_id"] == "s1":
                l["steps_mask"] = common.mask_from_skipped(self.STEPS, [3])
        errors = self._verify(lines)
        self.assertTrue(any("arm F" in e and "steps_mask" in e
                            for e in errors))

    def test_f_without_source_row_errors(self):
        lines = [l for l in self._lines() if l["arm"] != "D"]
        errors = self._verify(lines)
        self.assertTrue(any("arm F" in e and "no source row" in e
                            for e in errors))

    def test_f_without_recorded_source_errors(self):
        # a row in the old format (no recorded source) is rejected, not
        # trusted
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F":
                del l["source_skipped_steps"]
        errors = self._verify(lines)
        self.assertTrue(any("source_skipped_steps" in e for e in errors))

    def test_r_source_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "R" and l["sample_id"] == "s1":
                l["source_skipped_steps"] = [2]  # the C row now says [2, 6]
        errors = self._verify(lines)
        self.assertTrue(any("arm R" in e for e in errors))

    def test_e_mask_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "E" and l["sample_id"] == "s1":
                l["steps_mask"] = [1] * self.STEPS
        errors = self._verify(lines)
        self.assertTrue(any("arm E" in e and "steps_mask" in e
                            for e in errors))

    def test_e_mask_not_recomputable_errors(self):
        # without exactly all C samples the E mask cannot be
        # recomputed, so the analysis errors out
        lines = [l for l in self._lines()
                 if not (l["arm"] == "C" and l["sample_id"] == "s2")]
        errors = self._verify(lines)
        self.assertTrue(any("arm E mask cannot be recomputed" in e
                            for e in errors))

    def test_f_actual_skipped_steps_mismatch_errors(self):
        # the row's ACTUAL skipped steps must equal the zeros of its
        # mask/source schedule, not just record a matching source
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F" and l["sample_id"] == "s1":
                l["skipped_steps"] = [3]  # the D source says [3, 5]
        errors = self._verify(lines)
        self.assertTrue(any("arm F" in e and "actual skipped_steps" in e
                            for e in errors))

    def test_r_actual_skipped_steps_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "R" and l["sample_id"] == "s1":
                l["skipped_steps"] = [2]  # the C source says [2, 6]
        errors = self._verify(lines)
        self.assertTrue(any("arm R" in e and "actual skipped_steps" in e
                            for e in errors))

    def test_e_actual_skipped_steps_mismatch_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "E" and l["sample_id"] == "s1":
                l["skipped_steps"] = [0]  # not the recomputed mask's zeros
        errors = self._verify(lines)
        self.assertTrue(any("arm E" in e and "actual skipped_steps" in e
                            for e in errors))

    def test_steps_computed_inconsistent_errors(self):
        # steps_computed must equal num_steps - len(skipped_steps) on every
        # derived row
        for arm in ("E", "F", "R"):
            with self.subTest(arm=arm):
                lines = self._lines()
                for l in lines:
                    if l["arm"] == arm:
                        l["steps_computed"] = self.STEPS  # wrong
                        break
                errors = self._verify(lines)
                self.assertTrue(
                    any(f"arm {arm}" in e and "steps_computed" in e
                        for e in errors),
                    f"no steps_computed error for arm {arm}: {errors}")

    def test_derived_row_without_skipped_steps_errors(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "F":
                del l["skipped_steps"]
        errors = self._verify(lines)
        self.assertTrue(any("arm F" in e and "no skipped_steps" in e
                            for e in errors))


# ---------------------------------------------------------------------------
# LoRA scale check (run_bench.load_lora): peft 0.17.1 stores the per-adapter
# scaling as requested_scale * alpha / r (LoraLayer.set_scale multiplies the
# requested scale by the layer's alpha/r), so the check must compare each
# layer's scaling against that per-layer value, not the raw requested scale.
# peft 0.17.1 LoraLayer keeps the per-adapter alpha in `lora_alpha` (there is
# no `alpha` attribute); the mock must use the real attribute name or these
# tests would pass against a load_lora that reads the wrong attribute.
# ---------------------------------------------------------------------------

class _FakeLoraLayer:
    """Mirror of the peft 0.17.1 LoraLayer attributes load_lora inspects:
    scaling / lora_alpha / r dicts keyed by adapter name."""

    def __init__(self, alpha, r):
        self.lora_alpha = {"bench": float(alpha)}
        self.r = {"bench": float(r)}
        self.scaling = {"bench": self.lora_alpha["bench"] / self.r["bench"]}


class _FakeModule:
    def __init__(self, layers):
        self._layers = list(layers)

    def modules(self):
        return iter(self._layers)


class _FakePipe:
    """Fake pipe whose set_adapters either mirrors peft 0.17.1
    (scaling = scale * alpha / r) or applies the naive wrong semantics
    (scaling = scale)."""

    def __init__(self, peft_semantics=True, alpha=8.0, r=4.0):
        self.transformer = _FakeModule([_FakeLoraLayer(alpha, r),
                                        _FakeLoraLayer(alpha, r)])
        self.text_encoder = None
        self.text_encoder_2 = None
        self.peft_semantics = peft_semantics

    def load_lora_weights(self, repo_id, **kwargs):
        self.loaded = (repo_id, kwargs)

    def set_adapters(self, adapter_name, scale):
        for m in self.transformer.modules():
            if self.peft_semantics:
                # peft 0.17.1 LoraLayer.set_scale
                m.scaling[adapter_name] = (scale * m.lora_alpha[adapter_name]
                                           / m.r[adapter_name])
            else:
                m.scaling[adapter_name] = scale

    def get_active_adapters(self):
        return ["bench"]


class TestLoraScaleCheck(unittest.TestCase):
    def test_mock_uses_peft_attribute_names(self):
        # peft 0.17.1 LoraLayer stores the per-adapter alpha in `lora_alpha`,
        # not `alpha`; if the mock drifted back to `alpha` the scale-check
        # tests could pass against a load_lora reading the wrong attribute
        layer = _FakeLoraLayer(8.0, 4.0)
        self.assertEqual(layer.lora_alpha, {"bench": 8.0})
        self.assertFalse(hasattr(layer, "alpha"))

    def test_peft_scaling_accepted(self):
        # alpha/r = 2 and requested scale 0.5 -> peft stores 1.0, NOT 0.5;
        # the check must compare against 0.5 * 8 / 4 = 1.0 and pass (the old
        # compare-against-requested-scale check would wrongly fail here)
        pipe = _FakePipe(peft_semantics=True, alpha=8.0, r=4.0)
        run_bench.load_lora(pipe, "repo", "rev", "w.safetensors", 0.5, None)

    def test_naive_scaling_rejected(self):
        # a layer storing the raw requested scale (ignoring alpha/r) must
        # fail the check when alpha/r != 1
        pipe = _FakePipe(peft_semantics=False, alpha=8.0, r=4.0)
        with self.assertRaises(AssertionError):
            run_bench.load_lora(pipe, "repo", "rev", "w.safetensors", 0.5, None)

    def test_wrong_scale_rejected(self):
        # set_adapters applied 0.25 while 0.5 was requested
        pipe = _FakePipe(peft_semantics=True, alpha=8.0, r=4.0)
        original = pipe.set_adapters
        pipe.set_adapters = lambda name, scale: original(name, 0.25)
        with self.assertRaises(AssertionError):
            run_bench.load_lora(pipe, "repo", "rev", "w.safetensors", 0.5, None)

    def test_unit_alpha_over_r_still_checked(self):
        # alpha == r: peft scaling equals the requested scale, and a layer
        # that did not take the scale at all must still fail
        pipe = _FakePipe(peft_semantics=True, alpha=4.0, r=4.0)
        original = pipe.set_adapters
        pipe.set_adapters = lambda name, scale: original(name, 1.0)
        with self.assertRaises(AssertionError):
            run_bench.load_lora(pipe, "repo", "rev", "w.safetensors", 0.5, None)


# ---------------------------------------------------------------------------
# Expected sample ids: prompts.json x the run_config seeds,
# with the prompts hash verified -- never "whatever is in the manifest".
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestExpectedSampleIds(unittest.TestCase):
    def test_ids_are_prompts_x_seeds(self):
        prompts = common.load_prompts(common.prompts_path())
        rc = {"seeds": [0, 1], "smoke": False}
        ids = analyze.expected_sample_ids(rc, prompts)
        self.assertEqual(ids, [s["sample_id"]
                               for s in common.build_samples(prompts, [0, 1])])
        self.assertEqual(len(ids), 32)

    def test_smoke_truncates_prompts(self):
        prompts = common.load_prompts(common.prompts_path())
        rc = {"seeds": [0], "smoke": True}
        ids = analyze.expected_sample_ids(rc, prompts)
        self.assertEqual(ids, [s["sample_id"] for s in common.build_samples(
            prompts[:common.SMOKE["num_prompts"]], [0])])
        self.assertEqual(len(ids), common.SMOKE["num_prompts"])

    def test_missing_seeds_raise(self):
        prompts = common.load_prompts(common.prompts_path())
        with self.assertRaises(ValueError):
            analyze.expected_sample_ids({}, prompts)
        with self.assertRaises(ValueError):
            analyze.expected_sample_ids({"seeds": []}, prompts)

    def test_prompts_hash_verified(self):
        path = common.prompts_path()
        # matching hash: no raise
        analyze.check_prompts_hash(
            {"prompts_sha256": common.prompts_hash(path)}, path)
        with self.assertRaises(ValueError):
            analyze.check_prompts_hash({"prompts_sha256": "0" * 64}, path)
        with self.assertRaises(ValueError):
            analyze.check_prompts_hash({}, path)


# ---------------------------------------------------------------------------
# actual disagreement, peer dependence, direct drift, per-pair
# worst harm, tiled harm, matched static comparison, allow-missing arms,
# gates on the actual disagreement, markdown report
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestActualDisagreement(unittest.TestCase):
    def _lines(self):
        # steps=8, warmup=2 (turbo8-style); eligible steps 2..7 (6 per row)
        return [
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None,
             "num_steps": 8, "max_warmup_steps": 2, "skipped_steps": [2, 3]},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 0,
             "num_steps": 8, "max_warmup_steps": 2, "skipped_steps": [2, 4]},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 1,
             "num_steps": 8, "max_warmup_steps": 2, "skipped_steps": [2, 3]},
        ]

    def test_flips_and_rate(self):
        res = analyze.actual_disagreement(self._lines())
        # row c0: C skips {2,3}, D skips {2,4} -> flips at 3 and 4 = 2
        # row c1: identical schedules -> 0 flips
        self.assertTrue(res["evaluated"])
        self.assertEqual(res["rows"], 2)
        self.assertEqual(res["flips"], 2)
        self.assertEqual(res["denominator"], 12)  # 2 rows * (8 - 2)
        self.assertAlmostEqual(res["rate"], 2 / 12)
        ps = res["per_sample"]["dev/s1"]
        self.assertEqual(ps["flips"], 2)
        self.assertEqual(ps["rows"], 2)
        self.assertAlmostEqual(ps["rate"], 2 / 12)

    def test_warmup_steps_excluded(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "D" and l["composition"] == 0:
                l["skipped_steps"] = [1, 2, 4]  # step 1 is inside warmup
        res = analyze.actual_disagreement(lines)
        self.assertEqual(res["flips"], 2)  # still only steps 3 and 4

    def test_not_evaluated_without_arms(self):
        res = analyze.actual_disagreement(
            [{"arm": "A", "variant": "dev", "sample_id": "s1"}])
        self.assertFalse(res["evaluated"])
        self.assertIsNone(res["rate"])
        self.assertEqual(res["rows"], 0)


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestPeerDependence(unittest.TestCase):
    def test_counts_samples_with_differing_schedules(self):
        lines = [
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 0,
             "skipped_steps": [2, 3]},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 1,
             "skipped_steps": [2, 4]},
            {"arm": "D", "variant": "dev", "sample_id": "s2", "composition": 0,
             "skipped_steps": [3]},
            {"arm": "D", "variant": "dev", "sample_id": "s2", "composition": 1,
             "skipped_steps": [3]},
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None,
             "skipped_steps": [2]},
        ]
        out = analyze.peer_dependence(lines)
        self.assertEqual(out["dev"]["n_samples"], 2)
        self.assertEqual(out["dev"]["n_differing"], 1)
        self.assertEqual(out["dev"]["samples"], ["s1"])


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestDirectDrift(unittest.TestCase):
    def _lines(self):
        return [
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None,
             "skipped_steps": [2, 3]},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 0,
             "skipped_steps": [2, 4]},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 1,
             "skipped_steps": [2, 3]},
        ]

    def _f_vs_c(self):
        return {
            ("dev", "s1", 0): {"lpips": 0.02, "tiled_lpips": 0.06},
            ("dev", "s1", 1): {"lpips": 0.001, "tiled_lpips": 0.002},
        }

    def test_changed_pair_summary(self):
        out = analyze.direct_drift(self._f_vs_c(), self._lines())
        d = out["dev"]
        self.assertEqual(d["n_pairs"], 2)
        self.assertEqual(d["n_changed"], 1)  # only c0 differs from C
        ch = d["changed"]
        self.assertEqual(ch["n"], 1)
        self.assertAlmostEqual(ch["median"], 0.02)
        self.assertAlmostEqual(ch["p90"], 0.02)
        self.assertAlmostEqual(ch["max"], 0.02)
        self.assertEqual(ch["n_gt_001"], 1)   # 0.02 > 0.01
        self.assertEqual(ch["n_gt_005"], 0)   # 0.02 <= 0.05
        cht = d["changed_tiled"]
        self.assertAlmostEqual(cht["median"], 0.06)
        self.assertEqual(cht["n_gt_005"], 1)  # 0.06 > 0.05
        # the unchanged pair is in "all" but not in "changed"
        self.assertEqual(d["all"]["n"], 2)
        self.assertEqual(d["per_pair"]["s1/c0"]["changed"], True)
        self.assertEqual(d["per_pair"]["s1/c1"]["changed"], False)

    def test_no_changed_pairs(self):
        lines = self._lines()
        for l in lines:
            if l["arm"] == "D":
                l["skipped_steps"] = [2, 3]  # same as C
        out = analyze.direct_drift(self._f_vs_c(), lines)
        self.assertEqual(out["dev"]["n_changed"], 0)
        self.assertIsNone(out["dev"]["changed"])
        self.assertIsNotNone(out["dev"]["all"])


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestPairHarm(unittest.TestCase):
    def test_harm_pairs_and_summary(self):
        harm = {
            "s1": {"harm": 0.05, "per_composition": {0: 0.03, 1: 0.07},
                   "f": 0.1, "c": 0.05},
            "s2": {"harm": 0.01, "per_composition": {0: 0.01, 1: 0.01},
                   "f": 0.06, "c": 0.05},
        }
        pairs = analyze.harm_pairs(harm)
        self.assertEqual(pairs, {"s1/c0": 0.03, "s1/c1": 0.07,
                                 "s2/c0": 0.01, "s2/c1": 0.01})
        summ = analyze.summarize_pairs(pairs)
        self.assertEqual(summ["worst_pair"], {"pair": "s1/c1", "harm": 0.07})
        self.assertEqual(summ["per_sample_worst"]["s1"],
                         {"composition": "1", "harm": 0.07})
        self.assertEqual(summ["per_sample_worst"]["s2"]["harm"], 0.01)
        self.assertAlmostEqual(summ["max"], 0.07)
        self.assertAlmostEqual(summ["p90"], analyze.percentile(
            [0.03, 0.07, 0.01, 0.01], 90))

    def test_tiled_harm_pairs(self):
        lines = [
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None},
            {"arm": "F", "variant": "dev", "sample_id": "s1", "composition": 0},
            {"arm": "F", "variant": "dev", "sample_id": "s1", "composition": 1},
        ]
        index = analyze.index_records(lines)
        vs_a = {
            ("dev", "s1", "C", None): {"lpips": 0.05, "tiled_lpips": 0.08},
            ("dev", "s1", "F", 0): {"lpips": 0.08, "tiled_lpips": 0.20},
            ("dev", "s1", "F", 1): {"lpips": 0.12, "tiled_lpips": 0.10},
        }
        pairs = analyze.tiled_harm_pairs(vs_a, index)
        self.assertAlmostEqual(pairs["s1/c0"], 0.12)
        self.assertAlmostEqual(pairs["s1/c1"], 0.02)

    def test_tiled_harm_pairs_missing_f_metric_errors(self):
        lines = [
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None},
            {"arm": "F", "variant": "dev", "sample_id": "s1", "composition": 0},
        ]
        index = analyze.index_records(lines)
        vs_a = {("dev", "s1", "C", None): {"lpips": 0.05, "tiled_lpips": 0.08}}
        with self.assertRaises(ValueError):
            analyze.tiled_harm_pairs(vs_a, index)


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestEVsD0(unittest.TestCase):
    def _lines(self):
        return [
            {"arm": "E", "variant": "dev", "sample_id": "s1", "composition": 0},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 0},
            {"arm": "D", "variant": "dev", "sample_id": "s1", "composition": 1},
        ]

    def test_matched_static_comparison(self):
        index = analyze.index_records(self._lines())
        vs_a = {
            ("dev", "s1", "E", 0): {"lpips": 0.06},
            ("dev", "s1", "D", 0): {"lpips": 0.08},
            ("dev", "s1", "D", 1): {"lpips": 0.12},
        }
        out = analyze.e_vs_d0(vs_a, index)
        # E - D(c0) = 0.06 - 0.08 (composition 1 is NOT used)
        self.assertAlmostEqual(out["dev"]["per_sample"]["s1"], -0.02)
        self.assertAlmostEqual(out["dev"]["median"], -0.02)
        self.assertAlmostEqual(out["dev"]["mean"], -0.02)
        self.assertEqual(out["dev"]["n"], 1)

    def test_missing_counterpart_errors(self):
        lines = [l for l in self._lines()
                 if not (l["arm"] == "D" and l["composition"] == 0)]
        with self.assertRaises(ValueError):
            analyze.e_vs_d0({}, analyze.index_records(lines))


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestGatesActualDisagreement(unittest.TestCase):
    def test_gate1_uses_actual_rate(self):
        actual_ok = {"evaluated": True, "rate": 0.03, "flips": 3,
                     "denominator": 100, "rows": 2}
        actual_bad = {"evaluated": True, "rate": 0.10, "flips": 10,
                      "denominator": 100, "rows": 2}
        e_c_ok = {"median_signed_diff": 0.005, "mean_steps_e": 10.0,
                  "mean_steps_d": 12.0, "n": 32}
        gates = analyze.evaluate_gates(0.005, actual_ok, e_c_ok)
        self.assertTrue(gates[0]["evaluated"])
        self.assertTrue(gates[0]["passed"])
        gates = analyze.evaluate_gates(0.005, actual_bad, e_c_ok)
        self.assertTrue(gates[0]["evaluated"])
        self.assertFalse(gates[0]["passed"])

    def test_gate_not_evaluated_when_inputs_missing(self):
        gates = analyze.evaluate_gates(None, None, None)
        self.assertFalse(gates[0]["evaluated"])
        self.assertFalse(gates[0]["passed"])
        self.assertIn("not evaluated", gates[0]["detail"])
        self.assertFalse(gates[1]["evaluated"])
        actual_no_rate = {"evaluated": True, "rate": None}
        gates = analyze.evaluate_gates(0.005, actual_no_rate, None)
        self.assertFalse(gates[0]["evaluated"])


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestAllowMissingArms(unittest.TestCase):
    N_COMP = 2

    def _lines(self, skip=()):
        lines = []

        def rec(arm, comp, **kw):
            d = {"arm": arm, "variant": "dev", "sample_id": "p01-s0",
                 "composition": comp}
            d.update(kw)
            lines.append(d)

        rec("A", None)
        if "B" not in skip:
            rec("B", 0)
        # one skipped step (step 2) -> steps_computed = 8 - 1 = 7 everywhere
        rec("C", None, skipped_steps=[2], num_steps=8, max_warmup_steps=2,
            steps_computed=7)
        for c in range(self.N_COMP):
            if "D" not in skip:
                rec("D", c, skipped_steps=[2], num_steps=8, max_warmup_steps=2,
                    steps_computed=7)
        if "E" not in skip:
            # the E mask is recomputed from the C rows: mean steps_computed 7
            mask = common.static_mask(8, 7, 2)
            e_skipped = common.skipped_from_mask(mask)
            rec("E", 0, steps_mask=list(mask), skipped_steps=list(e_skipped),
                num_steps=8, steps_computed=8 - len(e_skipped))
        for c in range(self.N_COMP):
            if "F" not in skip:
                rec("F", c, source_skipped_steps=[2],
                    steps_mask=common.mask_from_skipped(8, [2]),
                    skipped_steps=[2], num_steps=8, steps_computed=7)
        if "R" not in skip:
            rec("R", None, source_skipped_steps=[2],
                steps_mask=common.mask_from_skipped(8, [2]),
                skipped_steps=[2], num_steps=8, steps_computed=7)
        return lines

    def test_full_matrix_without_allow_missing_errors(self):
        lines = self._lines(skip=("B", "R", "E"))
        errors = analyze.validate_full_matrix(lines, self.N_COMP, ["p01-s0"])
        self.assertTrue(any("arm B" in e for e in errors))
        self.assertTrue(any("arm R" in e for e in errors))
        self.assertTrue(any("arm E" in e for e in errors))

    def test_allow_missing_absent_arms_pass(self):
        lines = self._lines(skip=("B", "R", "E"))
        errors = analyze.validate_full_matrix(
            lines, self.N_COMP, ["p01-s0"], allow_missing=("B", "R", "E"))
        self.assertEqual(errors, [])
        verrors = analyze.verify_derived_schedules(
            lines, steps=8, warmup=2, expected_sample_ids=["p01-s0"],
            allow_missing=("B", "R", "E"))
        self.assertEqual(verrors, [])

    def test_allow_missing_partial_presence_still_errors(self):
        # arm B present but with a wrong composition: allowed-missing only
        # covers ENTIRELY absent arms
        lines = self._lines(skip=("R", "E"))
        for l in lines:
            if l["arm"] == "B":
                l["composition"] = None
        errors = analyze.validate_full_matrix(
            lines, self.N_COMP, ["p01-s0"], allow_missing=("B", "R", "E"))
        self.assertTrue(any("arm B" in e for e in errors))

    def test_present_derived_arm_without_source_errors(self):
        # F present but D absent (D allowed missing) -> error, never silent
        lines = self._lines(skip=("D", "B", "R", "E"))
        errors = analyze.validate_full_matrix(
            lines, self.N_COMP, ["p01-s0"],
            allow_missing=("B", "D", "R", "E"))
        self.assertTrue(any("arm F is present but its source arm D" in e
                            for e in errors))


@unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
class TestMarkdownReport(unittest.TestCase):
    def test_table_and_gallery(self):
        lines = [
            {"arm": "A", "variant": "dev", "sample_id": "s1", "composition": None,
             "image": "png/a.png"},
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None,
             "image": "png/c.png"},
            {"arm": "F", "variant": "dev", "sample_id": "s1", "composition": 0,
             "image": "png/f0.png"},
        ]
        report = {
            "allow_missing_arms": ["B"],
            "variants": {"dev": {
                "n_samples": 1,
                "allowed_missing_arms": ["B"],
                "primary_harm": {"evaluated": False,
                                 "not_evaluated_because": "missing arm(s): C, F"},
                "harm_pairs": {"per_pair": {"s1/c0": 0.05},
                               "worst_pair": {"pair": "s1/c0", "harm": 0.05},
                               "p90": 0.05, "max": 0.05, "per_sample_worst": {}},
                "harm_pairs_tiled": None,
                "actual_disagreement": {"evaluated": False},
                "disagreement": {"rate": None, "disagreements": 0, "total": 0},
                "peer_dependence": None,
                "direct_drift": None,
                "e_vs_c": None,
                "e_vs_d0": None,
                "secondary": {"evaluated": False,
                              "not_evaluated_because": "missing arm(s): B"},
                "replay_check": None,
                "gates": [{"name": "g1", "evaluated": False, "passed": False,
                           "detail": "not evaluated"}],
                "shadow_gate_verdict": None,
            }},
        }
        md = analyze.build_markdown_report(report, lines)
        self.assertIn("Allowed-missing arms: B", md)
        self.assertIn("| metric | value |", md)
        self.assertIn("not evaluated", md)
        self.assertIn("Worst-case gallery (top 8 pairs by harm)", md)
        self.assertIn("`s1/c0` harm=0.050000", md)
        self.assertIn("![A](png/a.png)", md)
        self.assertIn("![C](png/c.png)", md)
        self.assertIn("![F](png/f0.png)", md)


# ---------------------------------------------------------------------------
# adversarial compositions, shadow-diff ranking, --reuse-from,
# turbo8 with warmup 2
# ---------------------------------------------------------------------------

class TestAdversarialCompositions(unittest.TestCase):
    def _samples(self):
        # 4 prompts x 2 seeds = 8 samples
        return [{"sample_id": f"p{i}-s{s}", "prompt_id": f"p{i}", "seed": s}
                for i in range(4) for s in (0, 1)]

    def _ranks(self):
        # deterministic ranking: p0-s0 highest change ... p3-s1 lowest
        order = ["p0-s0", "p0-s1", "p1-s0", "p1-s1",
                 "p2-s0", "p2-s1", "p3-s0", "p3-s1"]
        return {sid: float(len(order) - i) for i, sid in enumerate(order)}

    def test_deterministic_partition_and_structure(self):
        samples = self._samples()
        ranks = self._ranks()
        a = common.adversarial_compositions(samples, ranks, n_compositions=3,
                                            batch_size=4)
        b = common.adversarial_compositions(samples, ranks, n_compositions=3,
                                            batch_size=4)
        self.assertEqual(a, b)  # deterministic
        self.assertEqual(len(a), 3)
        all_ids = sorted(s["sample_id"] for s in samples)
        prompt_of = {s["sample_id"]: s["prompt_id"] for s in samples}
        highs = {"p0-s0", "p0-s1"}  # top n_batches=2 ranked samples
        for comp in a:
            self.assertEqual(sorted(sid for batch in comp for sid in batch),
                             all_ids)  # full partition
            for batch in comp:
                self.assertEqual(len(batch), 4)
                # exactly one highest-change sample per batch
                self.assertEqual(len([sid for sid in batch if sid in highs]), 1)
                # no repeated prompt in a batch
                prompts = [prompt_of[sid] for sid in batch]
                self.assertEqual(len(set(prompts)), len(prompts))

    def test_greedy_corner_case_still_finds_partition(self):
        # 4 prompts x 2 seeds, batch size 3 -> 3 batches (sizes 3, 3, 2).
        # Ranked so the anchors are p1-s0, p2-s0, p3-s0 and the lows are
        # tried in the order p4-s0, p4-s1, p1-s1, p2-s1, p3-s1: greedy
        # dealing fills batches 0 and 1 before p3-s1 is tried, and p3-s1
        # then conflicts with every batch that has room (batch 2's anchor
        # carries prompt p3) -- the old greedy code raised "unplaceable
        # samples" here although a valid partition exists (e.g.
        # [p1-s0, p4-s0, p2-s1], [p2-s0, p4-s1, p3-s1], [p3-s0, p1-s1]).
        samples = [{"sample_id": f"p{i}-s{s}", "prompt_id": f"p{i}", "seed": s}
                   for i in range(1, 5) for s in (0, 1)]
        order = ["p1-s0", "p2-s0", "p3-s0", "p4-s0",
                 "p4-s1", "p1-s1", "p2-s1", "p3-s1"]
        ranks = {sid: float(len(order) - i) for i, sid in enumerate(order)}
        comps = common.adversarial_compositions(samples, ranks, 1, 3)
        self.assertEqual(len(comps), 1)
        comp = comps[0]
        self.assertEqual([len(b) for b in comp], [3, 3, 2])
        all_ids = sorted(s["sample_id"] for s in samples)
        prompt_of = {s["sample_id"]: s["prompt_id"] for s in samples}
        highs = {"p1-s0", "p2-s0", "p3-s0"}
        self.assertEqual(sorted(sid for b in comp for sid in b), all_ids)
        for batch in comp:
            self.assertEqual(len([sid for sid in batch if sid in highs]), 1)
            prompts = [prompt_of[sid] for sid in batch]
            self.assertEqual(len(set(prompts)), len(prompts))
        # deterministic
        self.assertEqual(comps,
                         common.adversarial_compositions(samples, ranks, 1, 3))

    def test_missing_rank_errors(self):
        samples = self._samples()
        ranks = self._ranks()
        del ranks["p3-s1"]
        with self.assertRaises(ValueError):
            common.adversarial_compositions(samples, ranks, 3, 4)

    def test_batch_size_one_errors(self):
        with self.assertRaises(ValueError):
            common.adversarial_compositions(self._samples(), self._ranks(), 3, 1)

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            common.adversarial_compositions(self._samples(), self._ranks(), 0, 4)
        with self.assertRaises(ValueError):
            common.adversarial_compositions([], self._ranks(), 3, 4)


class TestAdversarialCompositionsRealData(unittest.TestCase):
    """Adversarial compositions from the REAL ranking data:
    docs/results/flux-batch-decision/manifest.jsonl (arm D shadow rows of
    the dev run: 16 prompts x seeds 0,1, batch size 4, 3 compositions).

    The old greedy peer dealing failed on this data (a sample became
    unplaceable under the no-repeated-prompt rule although a valid partition
    exists); the exact assignment must build all 3 compositions.
    """

    MANIFEST = os.path.join(os.path.dirname(BENCH_DIR), "docs", "results",
                            "flux-batch-decision", "manifest.jsonl")

    def _samples_and_ranks(self):
        lines, _ = common.load_manifest(self.MANIFEST)
        ranks = common.mean_shadow_diffs(lines, variant="dev")
        samples = []
        seen = set()
        for line in lines:
            sid = line.get("sample_id")
            if sid is None or sid in seen:
                continue
            seen.add(sid)
            samples.append({"sample_id": sid,
                            "prompt_id": line["prompt_id"],
                            "seed": line["seed"]})
        return samples, ranks

    def test_real_ranking_builds_all_3_compositions(self):
        samples, ranks = self._samples_and_ranks()
        # the real run's shape: 16 prompts x 2 seeds = 32 samples
        self.assertEqual(len(samples), 32)
        per_prompt = {}
        for s in samples:
            per_prompt[s["prompt_id"]] = per_prompt.get(s["prompt_id"], 0) + 1
        self.assertEqual(sorted(per_prompt.values()), [2] * 16)
        # every sample must have a usable arm D shadow rank (the runner
        # errors out earlier otherwise)
        self.assertEqual(sorted(ranks),
                         sorted(s["sample_id"] for s in samples))
        comps = common.adversarial_compositions(
            samples, ranks, n_compositions=3, batch_size=4)
        self.assertEqual(len(comps), 3)
        all_ids = sorted(s["sample_id"] for s in samples)
        prompt_of = {s["sample_id"]: s["prompt_id"] for s in samples}
        ranked = sorted((s["sample_id"] for s in samples),
                        key=lambda sid: (-float(ranks[sid]), sid))
        highs = set(ranked[:8])  # one highest-change anchor per batch (32/4)
        for comp in comps:
            self.assertEqual(len(comp), 8)
            self.assertEqual(sorted(sid for b in comp for sid in b), all_ids)
            for batch in comp:
                self.assertEqual(len(batch), 4)
                self.assertEqual(len([sid for sid in batch if sid in highs]), 1)
                prompts = [prompt_of[sid] for sid in batch]
                self.assertEqual(len(set(prompts)), len(prompts))

    def test_real_ranking_deterministic(self):
        samples, ranks = self._samples_and_ranks()
        a = common.adversarial_compositions(samples, ranks, 3, 4)
        b = common.adversarial_compositions(samples, ranks, 3, 4)
        self.assertEqual(a, b)


class TestMeanShadowDiffs(unittest.TestCase):
    def test_mean_over_finite_diffs(self):
        lines = [
            {"arm": "D", "variant": "dev", "sample_id": "s1",
             "shadow": [{"diff_i": 0.1}, {"diff_i": 0.3}, {"diff_i": None}]},
            {"arm": "D", "variant": "dev", "sample_id": "s2",
             "shadow": [{"diff_i": 0.5}]},
            {"arm": "D", "variant": "other", "sample_id": "s1",
             "shadow": [{"diff_i": 9.9}]},
            {"arm": "C", "variant": "dev", "sample_id": "s1",
             "shadow": [{"diff_i": 7.7}]},
        ]
        out = common.mean_shadow_diffs(lines, variant="dev")
        self.assertAlmostEqual(out["s1"], 0.2)   # (0.1 + 0.3) / 2
        self.assertAlmostEqual(out["s2"], 0.5)
        # without the variant filter both variants' s1 rows merge
        out_all = common.mean_shadow_diffs(lines)
        self.assertAlmostEqual(out_all["s1"], (0.1 + 0.3 + 9.9) / 3)

    def test_sample_without_finite_diffs_is_absent(self):
        lines = [{"arm": "D", "variant": "dev", "sample_id": "s1",
                  "shadow": [{"diff_i": None}, {"below_i": True}]}]
        self.assertEqual(common.mean_shadow_diffs(lines, variant="dev"), {})


class TestReuseFrom(unittest.TestCase):
    def _cfg(self, **over):
        cfg = {"revisions": {"model": {"repo": "m", "revision": "r1"},
                             "lora": None},
               "versions": {"torch": "2.7.1"}, "steps": 28, "guidance": 3.5,
               "height": 1024, "width": 1024, "seeds": [0, 1],
               "prompts_sha256": "abc", "gpu_name": "H100", "batch_size": 4,
               "smoke": False, "threshold": 0.12, "max_warmup_steps": 8,
               "compositions": 3}
        cfg.update(over)
        return cfg

    def test_matching_configs_have_no_errors(self):
        self.assertEqual(
            common.reuse_compatibility_errors(self._cfg(), self._cfg()), [])

    def test_threshold_warmup_compositions_may_differ(self):
        src = self._cfg(threshold=0.12, max_warmup_steps=8, compositions=3)
        dst = self._cfg(threshold=0.2, max_warmup_steps=2, compositions=5)
        self.assertEqual(common.reuse_compatibility_errors(src, dst), [])

    def test_result_affecting_mismatch_errors(self):
        cases = (("steps", 8), ("guidance", 4.5), ("height", 512),
                 ("seeds", [0]), ("prompts_sha256", "xyz"),
                 ("gpu_name", "A100"), ("batch_size", 2), ("smoke", True),
                 ("versions", {"torch": "2.8.0"}),
                 ("revisions", {"model": {"repo": "m", "revision": "r2"},
                                "lora": None}))
        for key, val in cases:
            with self.subTest(key=key):
                errors = common.reuse_compatibility_errors(
                    self._cfg(), self._cfg(**{key: val}))
                self.assertTrue(any(e.startswith(key + ":") for e in errors),
                                f"no error for {key}: {errors}")

    def test_select_reuse_rows(self):
        src_lines = [
            {"arm": "A", "variant": "dev", "sample_id": "s1", "composition": None,
             "image": "png/a1.png"},
            {"arm": "B", "variant": "dev", "sample_id": "s1", "composition": 0,
             "image": "png/b1.png"},
            {"arm": "C", "variant": "dev", "sample_id": "s1", "composition": None,
             "image": "png/c1.png"},
            {"arm": "A", "variant": "other", "sample_id": "s1", "composition": None,
             "image": "png/a2.png"},
            {"arm": "A", "variant": "dev", "sample_id": "s9", "composition": None,
             "image": "png/a9.png"},
            {"arm": "A", "variant": "dev", "sample_id": "s2", "composition": None,
             "image": "png/missing.png"},
        ]
        dst_lines = [{"arm": "A", "variant": "dev", "sample_id": "s1",
                      "composition": None}]
        rows, skipped = common.select_reuse_rows(
            src_lines, dst_lines, "dev", ["s1", "s2"],
            lambda rel: rel != "png/missing.png")
        copied = {(r["arm"], r["sample_id"]) for r in rows}
        # A/s1 already in the target; C and the other variant are ignored;
        # s9 outside the matrix; s2's PNG missing -> only B/s1 is copied
        self.assertEqual(copied, {("B", "s1")})
        reasons = {r["sample_id"]: reason for r, reason in skipped}
        self.assertIn("already present", reasons["s1"])
        self.assertIn("not in the current", reasons["s9"])
        self.assertIn("PNG missing", reasons["s2"])


class TestTurbo8Warmup2(unittest.TestCase):
    """turbo8 (8 steps) must work with warmup 2."""

    def test_variant_default(self):
        v = common.VARIANTS["turbo8"]
        self.assertEqual(v["steps"], 8)
        self.assertEqual(v["warmup"], 2)
        self.assertLess(v["warmup"], v["steps"])

    def test_static_mask_with_warmup_2(self):
        for k in range(2, 9):
            with self.subTest(k=k):
                mask = common.static_mask(8, k, 2)
                self.assertEqual(len(mask), 8)
                self.assertEqual(sum(mask), k)
                self.assertEqual(mask[:2], [1, 1])
        with self.assertRaises(ValueError):
            common.static_mask(8, 1, 2)  # below the forced compute prefix

    def test_e_mask_from_c_rows_warmup_2(self):
        c_lines = [{"arm": "C", "sample_id": "s1", "steps_computed": 2},
                   {"arm": "C", "sample_id": "s2", "steps_computed": 8}]
        mask = common.e_mask_from_c_rows(c_lines, ["s1", "s2"], 8, 2)
        self.assertEqual(sum(mask), 5)  # mean(2, 8) = 5 computed steps
        self.assertEqual(mask, common.static_mask(8, 5, 2))

    def test_replay_mask_warmup_2(self):
        mask = common.mask_from_skipped(8, [2, 5, 7])
        self.assertEqual(common.skipped_from_mask(mask), [2, 5, 7])

    @unittest.skipUnless(HAVE_ANALYZE, "numpy required for analyze.py")
    def test_actual_disagreement_warmup_2_denominator(self):
        lines = [
            {"arm": "C", "variant": "turbo8", "sample_id": "s1",
             "composition": None, "num_steps": 8, "max_warmup_steps": 2,
             "skipped_steps": [2, 3, 4, 5, 6, 7]},
            {"arm": "D", "variant": "turbo8", "sample_id": "s1",
             "composition": 0, "num_steps": 8, "max_warmup_steps": 2,
             "skipped_steps": []},
        ]
        res = analyze.actual_disagreement(lines)
        self.assertTrue(res["evaluated"])
        self.assertEqual(res["denominator"], 6)  # 8 - 2, not the library default 8
        self.assertEqual(res["flips"], 6)
        self.assertAlmostEqual(res["rate"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
