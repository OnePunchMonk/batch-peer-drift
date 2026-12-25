#!/usr/bin/env python3
"""CPU integration test for the stage-1 bench.

Uses the REAL cache-dit 1.5.1 and diffusers FluxPipeline with a tiny random
config -- no downloads, no network, no GPU. A tiny FluxTransformer2DModel,
AutoencoderKL and FlowMatchEulerDiscreteScheduler are constructed in memory;
the text encoders/tokenizers are None because every call passes
prompt_embeds + pooled_prompt_embeds and output_type="latent".

The test drives the REAL factored functions from run_bench.py (not copies):
  - build_packed_latents: per-sample CPU noise packed with pipe._pack_latents
    (diffusers 0.36 FluxPipeline does not pack user latents)
  - make_cache_config / enable_cache / disable_cache / read_skipped_steps
  - install_shadow + call_pipeline

Assertions:
  - packed latents [B, (h/2)*(w/2), 64] are accepted by the pipeline;
  - uncached, cached B=1 and cached B=4 (with shadow) all run;
  - the shadow's batch decision equals the actual skipped steps, with one
    eligible record per non-warmup step and one row per batch sample;
  - replaying a B=1 schedule as a static steps mask reproduces the B=1
    cached output EXACTLY, and the mask-driven call skips exactly the mask's
    zero steps.

Run:  python bench/test_integration.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_common as common
import run_bench  # imports cleanly without torch; heavy imports live in main()

try:
    import torch
    import diffusers  # noqa: F401
    import transformers  # noqa: F401
    import cache_dit
    from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler,
                           FluxPipeline, FluxTransformer2DModel)
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

STEPS = 4
WARMUP = 1
THRESHOLD = 0.9  # high threshold: skips are likely with random weights, but
                 # every assertion below holds for any skip pattern
HEIGHT = WIDTH = 32
TXT_SEQ = 8
JOINT_DIM = 32
POOLED_DIM = 16


def _tiny_pipeline():
    """A tiny random FluxPipeline. No downloads: every component is
    constructed from a config with random weights."""
    torch.manual_seed(0)
    transformer = FluxTransformer2DModel(
        patch_size=1,
        in_channels=64,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=JOINT_DIM,
        pooled_projection_dim=POOLED_DIM,
        guidance_embeds=True,
        axes_dims_rope=(4, 4, 8),  # sums to attention_head_dim, all even
    )
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(32, 64),
        latent_channels=16,
        sample_size=HEIGHT,
        scaling_factor=0.3611,
        shift_factor=0.1159,
    )
    scheduler = FlowMatchEulerDiscreteScheduler()
    pipe = FluxPipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=None,
        tokenizer=None,
        text_encoder_2=None,
        tokenizer_2=None,
        transformer=transformer,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


@unittest.skipUnless(HAVE_DEPS, "torch/diffusers/transformers/cache-dit required")
class TestIntegration(unittest.TestCase):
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

    # -- helpers ----------------------------------------------------------------

    def _call(self, batch, **overrides):
        kwargs = dict(
            prompt_embeds=self.prompt_embeds[batch],
            pooled_prompt_embeds=self.pooled[batch],
            num_inference_steps=STEPS,
            guidance_scale=1.0,
            height=HEIGHT,
            width=WIDTH,
            latents=torch.cat(
                [self.latents[self.samples[i]["sample_id"]] for i in batch], dim=0),
            output_type="latent",
        )
        kwargs.update(overrides)
        return run_bench.call_pipeline(self.pipe, **kwargs)

    def _enable(self, mask=None):
        cfg = run_bench.make_cache_config(
            cache_dit, threshold=THRESHOLD, warmup=WARMUP, steps=STEPS, mask=mask)
        run_bench.enable_cache(cache_dit, self.pipe, cfg)

    # -- tests --------------------------------------------------------------------

    def test_packed_latents_accepted(self):
        # user latents must arrive packed as
        # [B, (h/2)*(w/2), 64]; FluxPipeline does not pack them itself.
        self.assertEqual(self.packed_shape[1], 64)
        for sid, lat in self.latents.items():
            self.assertEqual(tuple(lat.shape), (1,) + tuple(self.packed_shape),
                             f"bad packed shape for {sid}")
        out = self._call([0])
        self.assertEqual(tuple(out.images.shape), (1,) + tuple(self.packed_shape))
        out4 = self._call([0, 1, 2, 3])
        self.assertEqual(tuple(out4.images.shape), (4,) + tuple(self.packed_shape))

    def test_uncached_cached_shadow_and_replay(self):
        # uncached B=1 reference
        run_bench.disable_cache(cache_dit, self.pipe)
        out_ref = self._call([0])

        # cached B=1 (independent per-request decision)
        self._enable()
        out_c = self._call([0])
        skipped_c = run_bench.read_skipped_steps(self.pipe, STEPS)
        run_bench.disable_cache(cache_dit, self.pipe)
        self.assertTrue(all(0 <= s < STEPS for s in skipped_c))
        self.assertNotIn(0, skipped_c)  # step 0 always computes

        # cached B=4 with shadow: the batch decision must equal the actual
        # skipped steps
        self._enable()
        sh = run_bench.install_shadow(self.pipe, THRESHOLD)
        try:
            out_d = self._call([0, 1, 2, 3])
        finally:
            sh.uninstall()
        skipped_d = run_bench.read_skipped_steps(self.pipe, STEPS)
        run_bench.disable_cache(cache_dit, self.pipe)

        self.assertEqual(tuple(out_d.images.shape), (4,) + tuple(self.packed_shape))
        # one eligible similarity() call per non-warmup step, one row per sample
        self.assertEqual(len(sh.records), STEPS - WARMUP)
        for rec in sh.records:
            self.assertEqual(rec["batch_decision"], rec["step"] in skipped_d,
                             f"shadow decision at step {rec['step']} disagrees "
                             f"with actual skipped steps {skipped_d}")
            self.assertEqual(len(rec["rows"]), 4)

        # replay: a static mask equal to C's own skipped steps
        # must reproduce the B=1 cached output EXACTLY
        mask = common.mask_from_skipped(STEPS, skipped_c)
        self._enable(mask=mask)
        out_r = self._call([0])
        skipped_r = run_bench.read_skipped_steps(self.pipe, STEPS)
        run_bench.disable_cache(cache_dit, self.pipe)

        # a mask-driven call must skip exactly the mask's zero steps
        self.assertEqual(skipped_r, common.skipped_from_mask(mask))
        self.assertTrue(
            torch.equal(out_r.images, out_c.images),
            "static-mask replay did not reproduce the dynamic B=1 output exactly")
        # when steps were skipped, the cached output differs from uncached
        if skipped_c:
            self.assertFalse(torch.equal(out_c.images, out_ref.images))


if __name__ == "__main__":
    unittest.main(verbosity=2)
