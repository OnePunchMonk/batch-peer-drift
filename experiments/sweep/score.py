"""ImageReward and CLIP score of the saved multi-step images.

  modal run experiments/sweep/score.py [--smoke]
"""
import json
import os

import modal

CACHE = "/cache"
HERE = os.path.dirname(os.path.abspath(__file__))
SETUPS = "turbo8 hyper8 flux28 zimage krea2 ideogram ernie qwen".split()

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install("torch==2.1.2", "torchvision==0.16.2", "numpy<2", "setuptools<70",
                 "transformers==4.36.2", "huggingface_hub==0.24.7", "timm==0.6.13",
                 "fairscale==0.4.13", "diffusers==0.27.2", "datasets==2.19.0",
                 "image-reward==1.5", "git+https://github.com/openai/CLIP.git")
    .env({"HF_HOME": f"{CACHE}/hf"})
)
if os.path.exists(os.path.join(HERE, "prompts_stage2.json")):
    image = image.add_local_file(os.path.join(HERE, "prompts_stage2.json"),
                                 "/root/prompts.json")
app = modal.App("score")
volume = modal.Volume.from_name("diffusion-cache-bench")


@app.function(image=image, gpu="T4", memory=16384, timeout=3600,
              volumes={CACHE: volume})
def run(smoke: bool):
    import glob
    import torch
    import ImageReward
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    prompts = {p["id"]: p["prompt"] for p in json.load(open("/root/prompts.json"))}
    reward = ImageReward.load("ImageReward-v1.0", device="cuda")
    name = "openai/clip-vit-large-patch14"
    clip = CLIPModel.from_pretrained(name).to("cuda").eval()
    proc = CLIPProcessor.from_pretrained(name)
    out = f"{CACHE}/results/scores{'-smoke' if smoke else ''}.jsonl"
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(l)["path"] for l in f if l.endswith("\n")}
    for setup in SETUPS:
        files = []
        for kind in ("multi", "taylor"):
            for path in sorted(glob.glob(f"{CACHE}/results/sweep-{kind}-{setup}/png/*.png")):
                pid, tag = os.path.basename(path)[:-4].split("_", 1)
                if kind == "taylor" and (not tag.startswith("To1") or tag.startswith("To1fix")):
                    continue
                files.append((path, pid, tag))
        files = files[:4] if smoke else files
        with open(out, "a") as f:
            for path, pid, tag in files:
                if path in done:
                    continue
                img = Image.open(path).convert("RGB")
                with torch.no_grad():
                    r = float(reward.score(prompts[pid], img))
                    batch = proc(text=[prompts[pid]], images=img, return_tensors="pt",
                                 padding=True, truncation=True).to("cuda")
                    res = clip(**batch)
                    c = float((res.image_embeds * res.text_embeds).sum()) * 100
                f.write(json.dumps({"path": path, "setup": setup, "id": pid, "tag": tag,
                                    "reward": r, "clip": c}) + "\n")
        volume.commit()
        print(f"[score] {setup} {len(files)} images", flush=True)
    print("[score] finished", flush=True)


@app.local_entrypoint()
def main(smoke: bool = False):
    run.remote(smoke)
