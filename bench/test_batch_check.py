#!/usr/bin/env python3
"""CPU tests for bench/batch_check.py (stdlib unittest; no GPU, no network).

Covers:
  - count_flips: XOR of two skip schedules over eligible (non-warmup) steps
  - compare_pair: pixel difference on tiny arrays; LPIPS only for RGB images
  - diagnose (integration, real cache-dit 1.5.1 + diffusers FluxPipeline at
    the tiny random config from test_integration.py, driven through
    run_bench's real factored functions):
      * solo / batch / reversed-batch skip schedules and flips
      * the mask-driven replay skips exactly the batch schedule's steps
      * when a prompt's solo schedule equals the batch schedule, the static
        replay reproduces the solo output EXACTLY (pixel_max_abs == 0)
      * the stale-state check: batch size 1 -> 4 -> 1 must give identical
        solo results (cache-dit issue 1482 guard)
      * running diagnose twice gives identical results (no leftover state)

Run:  python bench/test_batch_check.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
    import bench_common as common
    import batch_check
    import run_bench
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False

try:
    import torch
    import diffusers  # noqa: F401
    import transformers  # noqa: F401
    import cache_dit
    from test_integration import (_tiny_pipeline, STEPS, WARMUP, THRESHOLD,
                                  HEIGHT, WIDTH, TXT_SEQ, JOINT_DIM, POOLED_DIM)
    HAVE_DEPS = HAVE_CORE
except ImportError:
    HAVE_DEPS = False


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_CORE, "numpy required for batch_check.py")
class TestCountFlips(unittest.TestCase):
    def test_basic_xor(self):
        # eligible steps 1..4 (warmup=1, steps=5)
        self.assertEqual(batch_check.count_flips([2, 3], [3, 4], 1, 5), 2)
        self.assertEqual(batch_check.count_flips([2], [2], 1, 5), 0)
        self.assertEqual(batch_check.count_flips([], [1, 2, 3, 4], 1, 5), 4)
        self.assertEqual(batch_check.count_flips([1, 2, 3, 4], [], 1, 5), 4)

    def test_warmup_steps_excluded(self):
        # differences inside the warmup range are not counted
        self.assertEqual(batch_check.count_flips([1], [], 2, 4), 0)
        self.assertEqual(batch_check.count_flips([0, 1], [1], 2, 4), 0)
        # step 1 differs (warmup, excluded) but step 2 differs too (eligible)
        self.assertEqual(batch_check.count_flips([1, 3], [2, 3], 2, 4), 1)
        self.assertEqual(batch_check.count_flips([3], [], 2, 4), 1)

    def test_empty_schedules(self):
        self.assertEqual(batch_check.count_flips(None, None, 1, 4), 0)
        self.assertEqual(batch_check.count_flips([], None, 0, 4), 0)


@unittest.skipUnless(HAVE_CORE, "numpy required for batch_check.py")
class TestComparePair(unittest.TestCase):
    def test_identical_arrays(self):
        a = np.zeros((4, 4), dtype=np.float32)
        out = batch_check.compare_pair(a, a.copy())
        self.assertEqual(out["pixel_mean_abs"], 0.0)
        self.assertEqual(out["pixel_max_abs"], 0.0)
        self.assertIsNone(out["lpips"])  # not an RGB image

    def test_pixel_difference(self):
        a = np.zeros((2, 2), dtype=np.float32)
        b = np.ones((2, 2), dtype=np.float32)
        out = batch_check.compare_pair(a, b)
        self.assertAlmostEqual(out["pixel_mean_abs"], 1.0)
        self.assertAlmostEqual(out["pixel_max_abs"], 1.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            batch_check.compare_pair(np.zeros((2, 2), dtype=np.float32),
                                     np.zeros((3, 3), dtype=np.float32))

    def test_small_rgb_image_skips_lpips(self):
        # below the 64px LPIPS gate even with a loss_fn supplied
        a = np.zeros((8, 8, 3), dtype=np.float32)
        out = batch_check.compare_pair(a, a.copy(), loss_fn=object())
        self.assertIsNone(out["lpips"])


# ---------------------------------------------------------------------------
# Integration: the tiny pipeline from test_integration.py
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_DEPS, "torch/diffusers/transformers/cache-dit required")
class TestDiagnoseIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = _tiny_pipeline()
        cls.samples = [
            {"sample_id": f"p{i}-s0", "prompt_id": f"p{i}", "prompt_index": i,
             "category": "test", "prompt": f"prompt {i}", "seed": 0,
             "latent_seed": common.latent_seed(0, i)}
            for i in range(4)
        ]
        cls.latents, cls.packed_shape = run_bench.build_packed_latents(
            torch, cls.pipe, cls.samples, HEIGHT, WIDTH)
        g = torch.Generator().manual_seed(1234)
        cls.prompt_embeds = torch.randn(4, TXT_SEQ, JOINT_DIM, generator=g)
        cls.pooled = torch.randn(4, POOLED_DIM, generator=g)

    def tearDown(self):
        run_bench.disable_cache(cache_dit, self.pipe)

    def _call_fn(self):
        """call_fn(indices) like the CLI's, but with the tiny pipeline's
        prompt_embeds and per-sample packed latents (identical noise per
        prompt solo and in the batch)."""
        pipe = self.pipe
        samples = self.samples
        latents = self.latents
        pe = self.prompt_embeds
        pooled = self.pooled

        def call_fn(indices):
            indices = list(indices)
            return run_bench.call_pipeline(
                pipe,
                prompt_embeds=pe[indices],
                pooled_prompt_embeds=pooled[indices],
                num_inference_steps=STEPS,
                guidance_scale=1.0,
                height=HEIGHT,
                width=WIDTH,
                latents=torch.cat([latents[samples[i]["sample_id"]]
                                   for i in indices], dim=0),
                output_type="latent",
            )
        return call_fn

    def _diagnose(self):
        return batch_check.diagnose(
            self.pipe, cache_dit, self._call_fn(), 4,
            threshold=THRESHOLD, warmup=WARMUP, steps=STEPS)

    def test_solo_batch_reversed_replay(self):
        result = self._diagnose()
        self.assertEqual(result["n_prompts"], 4)
        self.assertEqual(len(result["prompts"]), 4)
        for entry in result["prompts"]:
            # step 0 always computes; skipped steps in range
            self.assertNotIn(0, entry["solo_skipped"])
            self.assertTrue(all(0 <= s < STEPS for s in entry["solo_skipped"]))
            self.assertTrue(all(0 <= s < STEPS
                                for s in entry["batch_skipped"]))
            # flips are the XOR over eligible steps
            self.assertEqual(
                entry["flips_batch"],
                batch_check.count_flips(entry["solo_skipped"],
                                        result["batch_skipped"], WARMUP, STEPS))
            self.assertEqual(
                entry["flips_reversed"],
                batch_check.count_flips(entry["solo_skipped"],
                                        result["reversed_skipped"],
                                        WARMUP, STEPS))
            # latent outputs: pixel difference only, no LPIPS
            self.assertIn("pixel_mean_abs", entry["replay"])
            self.assertIsNone(entry["replay"]["lpips"])
            # when the solo schedule equals the batch schedule, the static
            # replay of that schedule at B=1 must reproduce the solo output
            # EXACTLY (the same faithfulness property test_integration
            # asserts for arm R)
            if entry["solo_skipped"] == result["batch_skipped"]:
                self.assertEqual(
                    entry["replay"]["pixel_max_abs"], 0.0,
                    f"prompt {entry['index']}: replay of an identical "
                    f"schedule changed the output")

    def test_stale_state_check_batch_size_1_to_4_to_1(self):
        # alternate batch size 1 -> 4 -> 1 and require the two
        # solo results to be identical (cache-dit issue 1482 guard)
        result = self._diagnose()
        self.assertTrue(
            result["stale_state"]["identical"],
            f"stale cache state across batch sizes: {result['stale_state']}")
        self.assertEqual(len(result["stale_state"]["per_prompt"]), 4)

    def test_diagnose_twice_identical(self):
        # no leftover cache state between diagnose runs
        r1 = self._diagnose()
        r2 = self._diagnose()
        self.assertEqual(r1["batch_skipped"], r2["batch_skipped"])
        self.assertEqual(r1["reversed_skipped"], r2["reversed_skipped"])
        for e1, e2 in zip(r1["prompts"], r2["prompts"]):
            self.assertEqual(e1["solo_skipped"], e2["solo_skipped"])
            self.assertEqual(e1["replay"]["pixel_max_abs"],
                             e2["replay"]["pixel_max_abs"])
        self.assertTrue(r2["stale_state"]["identical"])

    def test_needs_two_prompts(self):
        with self.assertRaises(ValueError):
            batch_check.diagnose(self.pipe, cache_dit, self._call_fn(), 1,
                                 threshold=THRESHOLD, warmup=WARMUP,
                                 steps=STEPS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
