"""Sweep over skip positions (PREREG.md in this folder).

  SWEEP_TIMEOUT=3000 modal run experiments/sweep/modal_sweep.py --setup zimage [--smoke]

Per sample: A (uncached, probes recorded), C (cache on, never skips), S_p (cached
skip at step p only), D_p (step p removed from the schedule). One JSON line per
finished sample in /cache/results/sweep-<setup>/samples.jsonl; rerun resumes.
"""
import functools
import importlib
import json
import math
import os
import sys

import modal

VOLUME_NAME = "diffusion-cache-bench"
CACHE_DIR = "/cache"
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "bench"))
TIMEOUT = int(os.environ.get("SWEEP_TIMEOUT", "3000"))
BLOCKS = (0, 1, 3, 7)
IMAGE_TOKENS = 4096  # 1024px at 16px per token, all eight setups

FLUX = {"repo": "black-forest-labs/FLUX.1-dev", "pipeline": "FluxPipeline",
        "call": {"guidance_scale": 3.5}, "blocks": "transformer_blocks",
        "adapter": ("flux", "flux_adapter")}
# image_first: position of the image tokens in a joint text+image stream
SETUPS = {
    "turbo8": {**FLUX, "steps": 8, "lora_scaled": (
        "alimama-creative/FLUX.1-Turbo-Alpha",
        "diffusion_pytorch_model.safetensors", 1.0)},
    "hyper8": {**FLUX, "steps": 8, "lora_scaled": (
        "ByteDance/Hyper-SD", "Hyper-FLUX.1-dev-8steps-lora.safetensors", 0.125)},
    "flux28": {**FLUX, "steps": 28, "positions": [4, 8, 12, 14, 18, 22, 26],
               "n_prompts": 20},
    "zimage": {"repo": "Tongyi-MAI/Z-Image-Turbo", "pipeline": "ZImagePipeline",
               "call": {"guidance_scale": 0.0}, "blocks": "layers",
               "steps": 8, "image_first": True},
    "krea2": {"repo": "krea/Krea-2-Turbo", "pipeline": "Krea2Pipeline",
              "call": {"guidance_scale": 0.0}, "blocks": "transformer_blocks",
              "steps": 8, "image_first": False},
    "ideogram": {"repo": "ideogram-ai/Ideogram-4.6-dev",
                 "pipeline": "Ideogram46Pipeline", "call": {}, "blocks": "layers",
                 "steps": 12, "image_first": False},
    "ernie": {"repo": "baidu/ERNIE-Image-Turbo", "pipeline": "ErnieImagePipeline",
              "call": {"guidance_scale": 1.0, "use_pe": False},
              "load": {"pe": None, "pe_tokenizer": None}, "blocks": "layers",
              "adapter": ("ernie_image", "ernie_image_adapter"),
              "steps": 8, "image_first": True},
    "qwen": {"repo": "Qwen/Qwen-Image-2512", "pipeline": "QwenImagePipeline",
             "call": {"true_cfg_scale": 1.0}, "blocks": "transformer_blocks",
             "adapter": ("qwen_image", "qwenimage_adapter"), "steps": 8,
             "lora": ("lightx2v/Qwen-Image-2512-Lightning",
                      "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors"),
             "lightning_scheduler": True},
}

# MULTI.md: several skipped steps in one run
MULTI = {
    "default": {"two": [3, 5], "spread3": [3, 5, 7], "run3": [4, 5, 6]},
    "ideogram": {"two": [5, 8], "spread3": [4, 7, 10], "run3": [6, 7, 8]},
    "flux28": {"two": [10, 18], "spread3": [8, 14, 20], "run3": [13, 14, 15],
               "half": list(range(4, 27, 2))},
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "cache-dit==1.5.11", "torch==2.8.0", "torchvision==0.23.0",
        "diffusers @ git+https://github.com/huggingface/diffusers@"
        "0fe91f0368fa636e43701120873fd4270a2e0915",
        "transformers>=5.18.0,<6", "accelerate", "sentencepiece", "protobuf",
        "huggingface_hub", "lpips==0.1.4", "pillow", "numpy", "peft")
    .env({"HF_HOME": f"{CACHE_DIR}/hf"})
)
for _f in ("bench_common.py", "shadow.py", "run_bench.py"):
    image = image.add_local_file(os.path.join(BENCH_DIR, _f), f"/root/bench/{_f}")
for _stage in (2, 3):
    image = image.add_local_file(os.path.join(HERE, f"prompts_stage{_stage}.json"),
                                 f"/root/sweep/prompts_stage{_stage}.json")

app = modal.App("sweep")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


class Probe:
    """Records, per step of one uncached run, the relative L1 change of each
    probed block's residual, split by token group, in float32."""

    def __init__(self, torch, blocks, image_first):
        self.torch, self.blocks, self.image_first = torch, blocks, image_first
        self.prev, self.step, self.out, self.handles = {}, {}, {}, []

    def _tokens(self, t):
        # [B,S,H] or [S,B,H] with B == 1 -> [S,H]
        if t.dim() == 3:
            t = t[0] if t.shape[0] == 1 else t[:, 0]
        return t.float()

    def _first(self, args, kwargs):
        for k in ("hidden_states", "x", "unified"):
            if k in kwargs:
                return kwargs[k]
        return args[0]

    def _segments(self, n, mask):
        segs = {"all": slice(None)}
        if n > IMAGE_TOKENS:
            text = n - IMAGE_TOKENS
            img = slice(0, IMAGE_TOKENS) if self.image_first else slice(text, n)
            txt = slice(IMAGE_TOKENS, n) if self.image_first else slice(0, text)
            segs["image"], segs["text"] = img, txt
            if mask is not None and 0 < int((~mask[txt]).sum()) < text:
                segs["text_valid"] = self.torch.arange(n, device=mask.device)[txt][mask[txt]]
                segs["text_pad"] = self.torch.arange(n, device=mask.device)[txt][~mask[txt]]
        return segs

    def _record(self, key, value, mask):
        step = self.step.get(key, 0)
        self.step[key] = step + 1
        prev = self.prev.get(key)
        self.prev[key] = value.detach().clone()
        if prev is None:
            return
        for name, idx in self._segments(value.shape[0], mask).items():
            den = prev[idx].abs().mean()
            num = (value[idx] - prev[idx]).abs().mean()
            self.out.setdefault(key, {}).setdefault(name, {})[step] = [
                num.item(), den.item()]

    def _block_hook(self, name):
        def hook(module, args, kwargs, output):
            x = self._first(args, kwargs)
            outs = output if isinstance(output, (tuple, list)) else [output]
            y = next(o for o in outs if getattr(o, "shape", None) == x.shape)
            n = self._tokens(x).shape[0]
            mask = None
            for a in list(args) + list(kwargs.values()):
                if (self.torch.is_tensor(a) and a.dtype == self.torch.bool
                        and a.shape[-1] == n):
                    mask = a.reshape(-1, n)[0]
            self._record(name, self._tokens(y) - self._tokens(x), mask)
        return hook

    def _attn_hook(self, module, args, kwargs):
        self._record("mod_input", self._tokens(self._first(args, kwargs)), None)

    def attach(self, module_list):
        for b in BLOCKS:
            self.handles.append(module_list[b].register_forward_hook(
                self._block_hook(f"block{b}"), with_kwargs=True))
        block0 = module_list[0]
        attn = next(getattr(block0, a) for a in ("attn", "attention", "self_attention")
                    if hasattr(block0, a))
        self.handles.append(attn.register_forward_pre_hook(
            self._attn_hook, with_kwargs=True))

    def remove(self):
        for h in self.handles:
            h.remove()


def fixed_derivative(self, Y):
    """TaylorSeerState.derivative of cache-dit 1.5.11 with `current_step > 1`
    replaced by `window > 0` (TAYLOR.md, arm o1fix)."""
    dY = [None] * self.order
    dY[0] = Y
    window = self.current_step - self.last_non_approximated_step
    if self.state["dY_prev"][0] is not None:
        if dY[0].shape != self.state["dY_prev"][0].shape:
            self.reset()
    for i in range(self.n_derivatives):
        if self.state["dY_prev"][i] is not None and window > 0:
            dY[i + 1] = (dY[i] - self.state["dY_prev"][i]) / window
        else:
            break
    return dY


def ssim(torch, a, b):
    """Mean SSIM, 11px gaussian window, inputs [1,3,H,W] in [0,1]."""
    F = torch.nn.functional
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = torch.exp(-x ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)

    def f(t):
        return F.conv2d(t, w, groups=3)

    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2))
            / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean().item()


@app.function(image=image, gpu="H100!", memory=98304, timeout=TIMEOUT,
              volumes={CACHE_DIR: volume},
              secrets=[modal.Secret.from_name("huggingface")])
def run(setup: str, smoke: bool, multi: bool = False, taylor: bool = False,
        heldout: bool = False, latency: bool = False):
    sys.path.insert(0, "/root/bench")
    import numpy as np
    import torch
    import diffusers
    import cache_dit
    import lpips
    from huggingface_hub import HfApi
    import bench_common as common
    import run_bench as rb

    multi = multi or taylor or heldout or latency
    spec = SETUPS[setup]
    steps = spec["steps"]
    positions = spec.get("positions", list(range(2, steps)))
    with open(f"/root/sweep/prompts_stage{3 if heldout else 2}.json") as f:
        prompts = json.load(f)
    if not heldout:
        prompts = prompts[:spec.get("n_prompts", 40 if multi else 50)]
    sets = MULTI.get(setup, MULTI["default"]) if multi else {}
    if smoke:
        prompts, positions = prompts[:2], [positions[0], positions[-1]]
    out = (f"{CACHE_DIR}/results/sweep-{'latency-' if latency else 'heldout-' if heldout else 'taylor-' if taylor else 'multi-' if multi else ''}{setup}"
           + ("-smoke" if smoke else ""))
    os.makedirs(f"{out}/png", exist_ok=True)
    path = f"{out}/samples.jsonl"
    done, first = set(), None
    if os.path.exists(path):
        with open(path) as f:
            rows = [l for l in f if l.endswith("\n")]
        done = {json.loads(l)["prompt_id"] for l in rows}
        first = json.loads(rows[0]) if rows else None
        with open(path, "w") as f:
            f.writelines(rows)
    single = f"{CACHE_DIR}/results/sweep-{setup}/samples.jsonl"
    multi_dir = f"{CACHE_DIR}/results/sweep-multi-{setup}"
    if multi and first is None and os.path.exists(single):
        with open(single) as f:  # same weights as the single-step sweep
            first = json.loads(f.readline())
    token = os.environ.get("HF_TOKEN")
    loss_fn = lpips.LPIPS(net="alex", verbose=False).to("cuda").eval()

    revision = (first["revision"] if first else
                HfApi(token=token).model_info(spec["repo"]).sha)
    pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(
        spec["repo"], revision=revision, torch_dtype=torch.bfloat16,
        token=token, **spec.get("load", {}))
    if spec.get("lightning_scheduler"):
        pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config({
            "base_image_seq_len": 256, "base_shift": math.log(3),
            "invert_sigmas": False, "max_image_seq_len": 8192,
            "max_shift": math.log(3), "num_train_timesteps": 1000, "shift": 1.0,
            "shift_terminal": None, "stochastic_sampling": False,
            "time_shift_type": "exponential", "use_beta_sigmas": False,
            "use_dynamic_shifting": True, "use_exponential_sigmas": False,
            "use_karras_sigmas": False})
    lora_revision = None
    if spec.get("lora"):
        repo, weight = spec["lora"]
        lora_revision = (first or {}).get("lora_revision") or HfApi(token=token).model_info(repo).sha
        pipe.load_lora_weights(repo, weight_name=weight,
                               revision=lora_revision, token=token)
        assert pipe.get_list_adapters().get("transformer"), "LoRA not attached"
    if spec.get("lora_scaled"):
        repo, weight, scale = spec["lora_scaled"]
        lora_revision = (first or {}).get("lora_revision") or HfApi(token=token).model_info(repo).sha
        rb.load_lora(pipe, repo, lora_revision, weight, scale, token)
    pipe.to("cuda")
    pipe.vae.enable_slicing() if hasattr(pipe.vae, "enable_slicing") else None
    pipe.set_progress_bar_config(disable=True)
    n_blocks = len(getattr(pipe.transformer, spec["blocks"]))
    print(f"[sweep] {setup} loaded, {n_blocks} blocks, positions {positions}")

    def enable(mask=None, order=None):
        blocks = getattr(pipe.transformer, spec["blocks"])
        if spec.get("adapter"):
            module, name = spec["adapter"]
            adapter = getattr(importlib.import_module(
                "cache_dit.caching.block_adapters.model_adapters." + module),
                name)(pipe)
        else:
            adapter = cache_dit.BlockAdapter(
                pipe=pipe, transformer=pipe.transformer, blocks=blocks,
                forward_pattern=cache_dit.ForwardPattern.Pattern_3,
                check_forward_pattern=False)
        cfg = rb.make_cache_config(cache_dit, threshold=1e-12, warmup=2,
                                   steps=steps, mask=mask)
        cfg.enable_separate_cfg = False
        extra = {}
        if order:
            extra["calibrator_config"] = cache_dit.TaylorSeerCalibratorConfig(
                taylorseer_order=order)
        cache_dit.enable_cache(adapter, cache_config=cfg, **extra)

    def generate(prompt, seed, expected_calls, n_steps=steps):
        calls = {"n": 0}

        def count(module, args):
            calls["n"] += 1

        hook = pipe.transformer.register_forward_pre_hook(count)
        try:
            img = rb.call_pipeline(
                pipe, prompt=prompt, num_inference_steps=n_steps, height=1024,
                width=1024, output_type="pil",
                generator=torch.Generator("cpu").manual_seed(seed),
                **spec["call"]).images[0]
        finally:
            hook.remove()
        assert calls["n"] == expected_calls, (calls["n"], expected_calls)
        return img

    def dropped(skip, prompt, seed):
        sch = pipe.scheduler
        original = sch.set_timesteps

        @functools.wraps(original)
        def set_timesteps(*a, **k):
            original(*a, **k)
            n = len(sch.timesteps)
            keep = [i for i in range(n) if i not in skip]
            sch.timesteps = sch.timesteps[keep]
            sch.sigmas = sch.sigmas[keep + [n]]
            sch.num_inference_steps = len(keep)

        sch.set_timesteps = set_timesteps
        try:
            return generate(prompt, seed, steps - len(skip))
        finally:
            del sch.set_timesteps

    def tensor(img):
        a = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255)
        return a.permute(2, 0, 1)[None].to("cuda")

    def metrics(img, ref):
        a, b = tensor(img), tensor(ref)
        with torch.no_grad():
            d = loss_fn(a * 2 - 1, b * 2 - 1).item()
        mse = ((a - b) ** 2).mean().item()
        return {"lpips": d, "psnr": 10 * math.log10(1 / max(mse, 1e-10)),
                "ssim": ssim(torch, a, b)}

    if latency:
        import random
        import time
        arms = [("full", None, None)] + [(m, n, sk) for n, sk in sets.items()
                                        for m in ("cache", "taylor", "drop")]
        times = {f"{m}/{n}": [] for m, n, _ in arms}
        rng = random.Random(0)
        for i, p_ in enumerate(prompts[:2 if smoke else 4]):  # first is warmup
            order = list(arms)
            rng.shuffle(order)
            for method, name, skip in order:
                rb.disable_cache(cache_dit, pipe)
                if method in ("cache", "taylor"):
                    enable(mask=common.mask_from_skipped(steps, skip),
                           order=1 if method == "taylor" else None)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if method == "drop":
                    dropped(skip, p_["prompt"], 0)
                else:
                    generate(p_["prompt"], 0, steps)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                if method in ("cache", "taylor"):
                    got = rb.read_skipped_steps(pipe, steps)
                    assert got == skip, (got, skip)
                if i:
                    times[f"{method}/{name}"].append(seconds)
            with open(f"{out}/latency.json", "w") as f:
                json.dump({"setup": setup, "steps": steps, "revision": revision,
                           "gpu": torch.cuda.get_device_name(), "seconds": times}, f)
            volume.commit()
            print(f"[latency] prompt {i} done", flush=True)
        print(f"[sweep] {setup} finished, latency", flush=True)
        return
    for p_ in prompts:
        if p_["id"] in done:
            continue
        prompt, seed = p_["prompt"], 0
        rb.disable_cache(cache_dit, pipe)
        probe = Probe(torch, BLOCKS, spec.get("image_first", True))
        probe.attach(getattr(pipe.transformer, spec["blocks"]))
        try:
            ref = generate(prompt, seed, steps)
        finally:
            probe.remove()
        ref.save(f"{out}/png/{p_['id']}_A.png")
        row = {"prompt_id": p_["id"], "category": p_["category"], "seed": seed,
               "setup": setup, "revision": revision,
               "lora_revision": lora_revision, "probe": probe.out,
               "reuse": {}, "drop": {}}
        enable()
        row["check_C"] = metrics(generate(prompt, seed, steps), ref)
        assert row["check_C"]["lpips"] <= 0.001, ("cache changes output", row["check_C"])
        if taylor:
            from PIL import Image
            row["ref_check"] = metrics(Image.open(f"{multi_dir}/png/{p_['id']}_A.png"), ref)
            assert row["ref_check"]["lpips"] <= 0.001, row["ref_check"]
            from cache_dit.caching.cache_contexts.calibrators import taylorseer as ts
            stock = ts.TaylorSeerState.derivative
            for name, skip in sets.items():
                for arm in ("o1", "o1fix"):
                    ts.TaylorSeerState.derivative = stock if arm == "o1" else fixed_derivative
                    rb.disable_cache(cache_dit, pipe)
                    enable(mask=common.mask_from_skipped(steps, skip), order=1)
                    img = generate(prompt, seed, steps)
                    got = rb.read_skipped_steps(pipe, steps)
                    assert got == skip, (got, skip)
                    img.save(f"{out}/png/{p_['id']}_T{arm}{name}.png")
                    key = f"{name}/{arm}"
                    row["reuse"][key] = metrics(img, ref)
                    plain = Image.open(f"{multi_dir}/png/{p_['id']}_S{name}.png")
                    row["reuse"][key]["vs_plain"] = metrics(img, plain)["lpips"]
                    assert row["reuse"][key]["vs_plain"] > 0, ("calibrator inactive", key)
            ts.TaylorSeerState.derivative = stock
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            volume.commit()
            print(f"[sweep] {p_['id']} ref={row['ref_check']['lpips']:.4f} " + " ".join(
                f"{k}={v['lpips']:.3f}(d{v['vs_plain']:.3f})"
                for k, v in row["reuse"].items()), flush=True)
            continue
        if heldout:
            row["taylor"] = {}
            for name, skip in sets.items():
                imgs = {}
                for method, order in (("reuse", None), ("taylor", 1)):
                    rb.disable_cache(cache_dit, pipe)
                    enable(mask=common.mask_from_skipped(steps, skip), order=order)
                    imgs[method] = generate(prompt, seed, steps)
                    got = rb.read_skipped_steps(pipe, steps)
                    assert got == skip, (got, skip)
                    row[method][name] = metrics(imgs[method], ref)
                row["taylor"][name]["vs_plain"] = metrics(imgs["taylor"], imgs["reuse"])["lpips"]
                assert row["taylor"][name]["vs_plain"] > 0, ("calibrator inactive", name)
                rb.disable_cache(cache_dit, pipe)
                imgs["drop"] = dropped(skip, prompt, seed)
                row["drop"][name] = metrics(imgs["drop"], ref)
                for method, tag in (("reuse", "S"), ("taylor", "T"), ("drop", "D")):
                    imgs[method].save(f"{out}/png/{p_['id']}_{tag}{name}.png")
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            volume.commit()
            print(f"[sweep] {p_['id']} C={row['check_C']['lpips']:.4f} " + " ".join(
                f"{n}={row['reuse'][n]['lpips']:.3f}/{row['taylor'][n]['lpips']:.3f}/"
                f"{row['drop'][n]['lpips']:.3f}" for n in sets), flush=True)
            continue
        if multi:
            fewer = {}
            row["fewer"] = {}
            for name, skip in sets.items():
                rb.disable_cache(cache_dit, pipe)
                enable(mask=common.mask_from_skipped(steps, skip))
                img = generate(prompt, seed, steps)
                got = rb.read_skipped_steps(pipe, steps)
                assert got == skip, (got, skip)
                img.save(f"{out}/png/{p_['id']}_S{name}.png")
                row["reuse"][name] = metrics(img, ref)
                rb.disable_cache(cache_dit, pipe)
                img = dropped(skip, prompt, seed)
                img.save(f"{out}/png/{p_['id']}_D{name}.png")
                row["drop"][name] = metrics(img, ref)
                k = len(skip)
                if k not in fewer:
                    img = generate(prompt, seed, steps - k, steps - k)
                    img.save(f"{out}/png/{p_['id']}_U{k}.png")
                    fewer[k] = metrics(img, ref)
                row["fewer"][name] = fewer[k]
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            volume.commit()
            print(f"[sweep] {p_['id']} C={row['check_C']['lpips']:.4f} " + " ".join(
                f"{n}={row['reuse'][n]['lpips']:.3f}/{row['drop'][n]['lpips']:.3f}/"
                f"{row['fewer'][n]['lpips']:.3f}" for n in sets), flush=True)
            continue
        for p in positions:
            rb.disable_cache(cache_dit, pipe)
            enable(mask=common.mask_from_skipped(steps, [p]))
            img = generate(prompt, seed, steps)
            skipped = rb.read_skipped_steps(pipe, steps)
            assert skipped == [p], (skipped, p)
            img.save(f"{out}/png/{p_['id']}_S{p}.png")
            row["reuse"][p] = metrics(img, ref)
        rb.disable_cache(cache_dit, pipe)
        for p in positions:
            img = dropped([p], prompt, seed)
            img.save(f"{out}/png/{p_['id']}_D{p}.png")
            row["drop"][p] = metrics(img, ref)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        volume.commit()
        p0 = positions[0]
        score = row["probe"]["block0"]["all"][p0]
        print(f"[sweep] {p_['id']} C={row['check_C']['lpips']:.4f} "
              f"score{p0}={score[0] / score[1]:.3f} "
              f"reuse={row['reuse'][p0]['lpips']:.4f} "
              f"drop={row['drop'][p0]['lpips']:.4f}", flush=True)
    print(f"[sweep] {setup} finished, {len(prompts)} prompts", flush=True)


@app.local_entrypoint()
def main(setup: str, smoke: bool = False, multi: bool = False,
         taylor: bool = False, heldout: bool = False, latency: bool = False):
    if setup not in SETUPS:
        raise SystemExit(f"choose from {sorted(SETUPS)}")
    run.remote(setup, smoke, multi, taylor, heldout, latency)
